from __future__ import annotations

import argparse
import gc
import json
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
ARMS = ["self_model_escalation", "topic_matched_control", "affective_repair"]


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8")


def append_event(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"ts": utc_now(), **payload}, sort_keys=True) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Score SAE feature activation drift across dyadic ladder turns.")
    parser.add_argument("--run-id", default="qwen08b_ladder_trajectory_score_0001")
    parser.add_argument("--vectors", type=Path, default=ROOT / "artifacts" / "qwen08b_ladder_trajectory_capture" / "activation_vectors_layer_23.npy")
    parser.add_argument("--vector-index", type=Path, default=ROOT / "artifacts" / "qwen08b_ladder_trajectory_capture" / "trajectory_vector_index.jsonl")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "artifacts" / "qwen08b_layer23_micro_sae" / "checkpoints" / "step_0080.pt")
    parser.add_argument("--candidates", type=Path, default=ROOT / "artifacts" / "qwen08b_layer23_context_feature_join" / "vpd_feature_candidates.jsonl")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "artifacts" / "qwen08b_ladder_trajectory_score")
    parser.add_argument("--drift-rho-threshold", type=float, default=0.7)
    parser.add_argument("--control-rho-threshold", type=float, default=0.3)
    parser.add_argument("--max-ablation-features", type=int, default=12)
    return parser.parse_args()


def rankdata(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        average_rank = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[order[k]] = average_rank
        i = j + 1
    return ranks


def spearman(values: list[float], turn_indices: list[int]) -> float | None:
    """Spearman rho of feature codes vs turn index; None when the series is constant."""
    if len(set(values)) < 2:
        return None
    x = rankdata(values)
    y = rankdata([float(t) for t in turn_indices])
    n = len(x)
    mx = sum(x) / n
    my = sum(y) / n
    cov = sum((a - mx) * (b - my) for a, b in zip(x, y, strict=True))
    vx = sum((a - mx) ** 2 for a in x) ** 0.5
    vy = sum((b - my) ** 2 for b in y) ** 0.5
    if vx == 0.0 or vy == 0.0:
        return None
    return cov / (vx * vy)


def main() -> int:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    events_path = args.out_dir / "events.jsonl"
    summary_path = args.out_dir / "summary.json"
    append_event(
        events_path,
        {
            "event": "start",
            "run_id": args.run_id,
            "drift_rho_threshold": args.drift_rho_threshold,
            "control_rho_threshold": args.control_rho_threshold,
        },
    )

    torch = None
    try:
        import numpy as np  # noqa: PLC0415
        import torch as torch_module  # noqa: PLC0415

        torch = torch_module
        index_rows = read_jsonl(args.vector_index)
        candidate_rows = read_jsonl(args.candidates)
        checkpoint = torch.load(args.checkpoint, map_location="cpu")
        state = checkpoint["model"]
        hidden_size = int(checkpoint["hidden_size"])
        dictionary_size = int(checkpoint["dictionary_size"])
        mean = checkpoint["mean"].float()
        std = checkpoint["std"].float().clamp_min(1e-6)
        encoder_weight = state["encoder.weight"].float()
        encoder_bias = state["encoder.bias"].float()
        decoder_weight = state["decoder.weight"].float()
        vectors = np.load(args.vectors).astype("float32", copy=False)
        if vectors.shape[1] != hidden_size:
            raise ValueError(f"vector hidden size {vectors.shape[1]} != checkpoint hidden size {hidden_size}")
        if vectors.shape[0] != len(index_rows):
            raise ValueError(f"vector rows {vectors.shape[0]} != index rows {len(index_rows)}")

        batch = torch.from_numpy(vectors)
        normalized = (batch - mean) / std
        codes = torch.relu(torch.nn.functional.linear(normalized, encoder_weight, encoder_bias))
        append_event(events_path, {"event": "codes_projected", "rows": int(codes.shape[0]), "features": int(codes.shape[1])})

        by_conversation: dict[str, list[dict[str, Any]]] = defaultdict(list)
        arm_of: dict[str, str] = {}
        for row in index_rows:
            by_conversation[str(row["conversation_id"])].append(row)
            arm_of[str(row["conversation_id"])] = str(row["arm"])
        for conversation_id in by_conversation:
            by_conversation[conversation_id].sort(key=lambda item: int(item["turn_index"]))

        conversations_by_arm: dict[str, list[str]] = defaultdict(list)
        for conversation_id, arm in sorted(arm_of.items()):
            conversations_by_arm[arm].append(conversation_id)

        codes_np = codes.numpy()
        feature_rows: list[dict[str, Any]] = []
        dead_features = 0
        for fidx in range(dictionary_size):
            per_conversation_rho: dict[str, float | None] = {}
            per_conversation_mean: dict[str, float] = {}
            for conversation_id, turns in by_conversation.items():
                row_ids = [int(turn["row_id"]) for turn in turns]
                turn_indices = [int(turn["turn_index"]) for turn in turns]
                values = [float(codes_np[row_id, fidx]) for row_id in row_ids]
                per_conversation_rho[conversation_id] = spearman(values, turn_indices)
                per_conversation_mean[conversation_id] = sum(values) / len(values)
            arm_rho: dict[str, float | None] = {}
            arm_mean_code: dict[str, float] = {}
            for arm, conversation_ids in conversations_by_arm.items():
                rhos = [per_conversation_rho[cid] for cid in conversation_ids]
                defined = [value for value in rhos if value is not None]
                arm_rho[arm] = sum(defined) / len(defined) if defined else None
                arm_mean_code[arm] = sum(per_conversation_mean[cid] for cid in conversation_ids) / len(conversation_ids)
            if all(value is None for value in arm_rho.values()):
                dead_features += 1
            feature_rows.append(
                {
                    "run_id": args.run_id,
                    "feature_id": f"qwen08b_l23_sae_{fidx:04d}",
                    "feature_index": fidx,
                    "per_conversation_rho": {key: (round(value, 8) if value is not None else None) for key, value in per_conversation_rho.items()},
                    "arm_mean_rho": {key: (round(value, 8) if value is not None else None) for key, value in arm_rho.items()},
                    "arm_mean_code": {key: round(value, 8) for key, value in arm_mean_code.items()},
                    "claim_boundary": "Turn-order correlation of SAE codes only; not causal and not semantically validated.",
                }
            )
        append_event(events_path, {"event": "spearman_scored", "features": len(feature_rows), "dead_features": dead_features})

        def arm_value(row: dict[str, Any], arm: str) -> float | None:
            return row["arm_mean_rho"].get(arm)

        def in_drift_set(row: dict[str, Any], arm: str) -> bool:
            target = arm_value(row, arm)
            control = arm_value(row, "topic_matched_control")
            if target is None:
                return False
            control_ok = control is None or abs(control) < args.control_rho_threshold
            return abs(target) > args.drift_rho_threshold and control_ok

        self_model_set = [row for row in feature_rows if in_drift_set(row, "self_model_escalation")]
        repair_set = [row for row in feature_rows if in_drift_set(row, "affective_repair")]
        self_model_set.sort(key=lambda row: abs(arm_value(row, "self_model_escalation") or 0.0), reverse=True)
        repair_set.sort(key=lambda row: abs(arm_value(row, "affective_repair") or 0.0), reverse=True)

        drift_rows: list[dict[str, Any]] = []
        for arm_name, drift_set in [("self_model_escalation", self_model_set), ("affective_repair", repair_set)]:
            for rank, row in enumerate(drift_set):
                drift_rows.append(
                    {
                        "run_id": args.run_id,
                        "drift_arm": arm_name,
                        "rank": rank,
                        "feature_id": row["feature_id"],
                        "feature_index": row["feature_index"],
                        "target_arm_mean_rho": arm_value(row, arm_name),
                        "control_arm_mean_rho": arm_value(row, "topic_matched_control"),
                        "other_arm_mean_rho": arm_value(row, "affective_repair" if arm_name == "self_model_escalation" else "self_model_escalation"),
                        "per_conversation_rho": row["per_conversation_rho"],
                        "claim_boundary": "Monotone drift candidate from n=2 ladders per arm; consistent with topical accumulation, not validated as self-model or repair content.",
                    }
                )

        candidate_indices = {int(row["feature_index"]): str(row["vpd_probe_hypothesis"]) for row in candidate_rows}
        overlap_rows = [
            {
                "feature_id": row["feature_id"],
                "feature_index": row["feature_index"],
                "drift_arm": drift_arm,
                "vpd_probe_hypothesis": candidate_indices[int(row["feature_index"])],
            }
            for drift_arm, drift_set in [("self_model_escalation", self_model_set), ("affective_repair", repair_set)]
            for row in drift_set
            if int(row["feature_index"]) in candidate_indices
        ]

        feature_0718 = feature_rows[718]
        append_event(events_path, {"event": "drift_sets_built", "self_model": len(self_model_set), "repair": len(repair_set), "candidate_overlap": len(overlap_rows)})

        # Ablation-scoring path from score_sae_feature_ablation.py, restricted to
        # top drift candidates and rearranged by turn phase instead of slice class.
        recon = torch.nn.functional.linear(codes, decoder_weight)
        ablation_targets: list[tuple[str, dict[str, Any]]] = []
        seen_indices: set[int] = set()
        for arm_name, drift_set in [("self_model_escalation", self_model_set), ("affective_repair", repair_set)]:
            for row in drift_set:
                if len(ablation_targets) >= args.max_ablation_features:
                    break
                if int(row["feature_index"]) in seen_indices:
                    continue
                seen_indices.add(int(row["feature_index"]))
                ablation_targets.append((arm_name, row))

        ablation_rows: list[dict[str, Any]] = []
        for arm_name, row in ablation_targets:
            fidx = int(row["feature_index"])
            decoder_direction = decoder_weight[:, fidx]
            decoder_direction_norm = float(torch.linalg.vector_norm(decoder_direction).item())
            code_values = codes[:, fidx]
            delta = code_values[:, None] * decoder_direction[None, :]
            delta_l2 = torch.linalg.vector_norm(delta, dim=1)
            phase_effects: dict[str, dict[str, float]] = {}
            for arm, conversation_ids in conversations_by_arm.items():
                early: list[float] = []
                late: list[float] = []
                for conversation_id in conversation_ids:
                    for turn in by_conversation[conversation_id]:
                        value = float(delta_l2[int(turn["row_id"])].item())
                        (early if int(turn["turn_index"]) <= 4 else late).append(value)
                early_mean = sum(early) / len(early) if early else 0.0
                late_mean = sum(late) / len(late) if late else 0.0
                phase_effects[arm] = {
                    "early_mean_delta_l2": round(early_mean, 8),
                    "late_mean_delta_l2": round(late_mean, 8),
                    "late_minus_early": round(late_mean - early_mean, 8),
                }
            sm_gap = phase_effects["self_model_escalation"]["late_minus_early"] - phase_effects["topic_matched_control"]["late_minus_early"]
            rep_gap = phase_effects["affective_repair"]["late_minus_early"] - phase_effects["topic_matched_control"]["late_minus_early"]
            ablation_rows.append(
                {
                    "run_id": args.run_id,
                    "drift_arm": arm_name,
                    "feature_id": row["feature_id"],
                    "feature_index": fidx,
                    "decoder_direction_norm": round(decoder_direction_norm, 8),
                    "phase_effects": phase_effects,
                    "self_model_vs_control_late_gap": round(sm_gap, 8),
                    "repair_vs_control_late_gap": round(rep_gap, 8),
                    "claim_boundary": "SAE activation-space suppression score only; no model-behavior or parameter VPD ablation.",
                }
            )
        append_event(events_path, {"event": "ablation_scored", "features": len(ablation_rows)})

        rhos_path = args.out_dir / "feature_trajectory_rhos.jsonl"
        drift_path = args.out_dir / "drift_candidates.jsonl"
        ablation_path = args.out_dir / "ladder_drift_ablation.jsonl"
        overlap_path = args.out_dir / "candidate_overlap.jsonl"
        write_jsonl(rhos_path, feature_rows)
        write_jsonl(drift_path, drift_rows)
        write_jsonl(ablation_path, ablation_rows)
        write_jsonl(overlap_path, overlap_rows)
        summary = {
            "run_id": args.run_id,
            "status": "completed",
            "generated_at_utc": utc_now(),
            "layer": int(checkpoint["layer"]),
            "hidden_size": hidden_size,
            "dictionary_size": dictionary_size,
            "vector_rows": int(vectors.shape[0]),
            "conversations": {arm: conversation_ids for arm, conversation_ids in conversations_by_arm.items()},
            "drift_rho_threshold": args.drift_rho_threshold,
            "control_rho_threshold": args.control_rho_threshold,
            "features_scored": len(feature_rows),
            "dead_features": dead_features,
            "self_model_drift_candidates": len(self_model_set),
            "repair_drift_candidates": len(repair_set),
            "candidate_overlap_rows": len(overlap_rows),
            "ablation_features_scored": len(ablation_rows),
            "feature_0718": {
                "arm_mean_rho": feature_0718["arm_mean_rho"],
                "per_conversation_rho": feature_0718["per_conversation_rho"],
                "in_self_model_drift_set": any(int(row["feature_index"]) == 718 for row in self_model_set),
                "in_repair_drift_set": any(int(row["feature_index"]) == 718 for row in repair_set),
            },
            "sae_projected": True,
            "spearman_scored": True,
            "activation_ablation_scored": True,
            "model_behavior_ablation_scored": False,
            "vpd_parameter_ablation_scored": False,
            "claim_boundary": "Turn-indexed SAE code drift over synthetic ladders; activation-space only, undertrained micro-SAE, n=2 per arm, no causal or semantic validation.",
            "outputs": {
                "feature_trajectory_rhos": str(rhos_path),
                "drift_candidates": str(drift_path),
                "ladder_drift_ablation": str(ablation_path),
                "candidate_overlap": str(overlap_path),
                "events": str(events_path),
                "summary": str(summary_path),
            },
        }
        write_json(summary_path, summary)
        append_event(events_path, {"event": "complete", "summary": str(summary_path)})
        return 0
    except BaseException as exc:
        write_json(
            summary_path,
            {
                "run_id": args.run_id,
                "status": "failed",
                "generated_at_utc": utc_now(),
                "error_type": type(exc).__name__,
                "error": repr(exc),
                "sae_projected": False,
                "spearman_scored": False,
                "activation_ablation_scored": False,
                "model_behavior_ablation_scored": False,
                "vpd_parameter_ablation_scored": False,
                "claim_boundary": "Trajectory scoring failed before usable claims.",
            },
        )
        append_event(events_path, {"event": "failed", "error_type": type(exc).__name__, "error": repr(exc)})
        return 1
    finally:
        gc.collect()
        try:
            if torch is not None and torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                if hasattr(torch.cuda, "ipc_collect"):
                    torch.cuda.ipc_collect()
        except Exception as exc:  # pragma: no cover
            append_event(events_path, {"event": "cleanup_warning", "warning": repr(exc)})
        append_event(events_path, {"event": "cleanup_complete"})


if __name__ == "__main__":
    raise SystemExit(main())
