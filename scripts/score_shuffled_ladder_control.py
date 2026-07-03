from __future__ import annotations

import argparse
import gc
import json
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from score_ladder_feature_trajectories import rankdata, spearman  # noqa: F401 (rankdata used via spearman)


ROOT = Path(__file__).resolve().parents[1]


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
    parser = argparse.ArgumentParser(description="Test whether ladder drift candidates survive a shuffled-turn-order control.")
    parser.add_argument("--run-id", default="qwen08b_ladder_shuffle_score_0001")
    parser.add_argument("--vectors", type=Path, default=ROOT / "artifacts" / "qwen08b_ladder_shuffle_capture" / "activation_vectors_layer_23.npy")
    parser.add_argument("--vector-index", type=Path, default=ROOT / "artifacts" / "qwen08b_ladder_shuffle_capture" / "trajectory_vector_index.jsonl")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "artifacts" / "qwen08b_layer23_micro_sae" / "checkpoints" / "step_0080.pt")
    parser.add_argument("--drift-candidates", type=Path, default=ROOT / "artifacts" / "qwen08b_ladder_trajectory_score" / "drift_candidates.jsonl")
    parser.add_argument("--drift-arm", default="self_model_escalation")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "artifacts" / "qwen08b_ladder_shuffle_score")
    parser.add_argument("--drift-rho-threshold", type=float, default=0.7)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    events_path = args.out_dir / "events.jsonl"
    summary_path = args.out_dir / "summary.json"
    append_event(events_path, {"event": "start", "run_id": args.run_id, "drift_arm": args.drift_arm})

    torch = None
    try:
        import numpy as np  # noqa: PLC0415
        import torch as torch_module  # noqa: PLC0415

        torch = torch_module
        index_rows = read_jsonl(args.vector_index)
        drift_rows = [row for row in read_jsonl(args.drift_candidates) if str(row["drift_arm"]) == args.drift_arm]
        checkpoint = torch.load(args.checkpoint, map_location="cpu")
        state = checkpoint["model"]
        hidden_size = int(checkpoint["hidden_size"])
        dictionary_size = int(checkpoint["dictionary_size"])
        mean = checkpoint["mean"].float()
        std = checkpoint["std"].float().clamp_min(1e-6)
        encoder_weight = state["encoder.weight"].float()
        encoder_bias = state["encoder.bias"].float()
        vectors = np.load(args.vectors).astype("float32", copy=False)
        if vectors.shape[1] != hidden_size:
            raise ValueError(f"vector hidden size {vectors.shape[1]} != checkpoint hidden size {hidden_size}")
        if vectors.shape[0] != len(index_rows):
            raise ValueError(f"vector rows {vectors.shape[0]} != index rows {len(index_rows)}")

        batch = torch.from_numpy(vectors)
        normalized = (batch - mean) / std
        codes = torch.relu(torch.nn.functional.linear(normalized, encoder_weight, encoder_bias)).numpy()
        append_event(events_path, {"event": "codes_projected", "rows": int(codes.shape[0])})

        by_conversation: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in index_rows:
            by_conversation[str(row["conversation_id"])].append(row)
        for conversation_id in by_conversation:
            by_conversation[conversation_id].sort(key=lambda item: int(item["position_index"]))

        result_rows: list[dict[str, Any]] = []
        surviving = 0
        for drift_row in drift_rows:
            fidx = int(drift_row["feature_index"])
            per_conversation_shuffled: dict[str, float | None] = {}
            per_conversation_original_label: dict[str, float | None] = {}
            for conversation_id, turns in by_conversation.items():
                values = [float(codes[int(turn["row_id"]), fidx]) for turn in turns]
                positions = [int(turn["position_index"]) for turn in turns]
                original_labels = [int(turn["turn_index"]) for turn in turns]
                per_conversation_shuffled[conversation_id] = spearman(values, positions)
                per_conversation_original_label[conversation_id] = spearman(values, original_labels)
            defined = [value for value in per_conversation_shuffled.values() if value is not None]
            shuffled_mean = sum(defined) / len(defined) if defined else None
            defined_label = [value for value in per_conversation_original_label.values() if value is not None]
            label_mean = sum(defined_label) / len(defined_label) if defined_label else None
            survives = shuffled_mean is not None and abs(shuffled_mean) > args.drift_rho_threshold
            surviving += int(survives)
            result_rows.append(
                {
                    "run_id": args.run_id,
                    "feature_id": drift_row["feature_id"],
                    "feature_index": fidx,
                    "original_rank": int(drift_row["rank"]),
                    "original_target_arm_mean_rho": drift_row["target_arm_mean_rho"],
                    "shuffled_position_mean_rho": round(shuffled_mean, 8) if shuffled_mean is not None else None,
                    "shuffled_vs_original_label_mean_rho": round(label_mean, 8) if label_mean is not None else None,
                    "per_conversation_shuffled_rho": {key: (round(value, 8) if value is not None else None) for key, value in per_conversation_shuffled.items()},
                    "survives_shuffle": survives,
                    "claim_boundary": "Shuffled-order activation statistic only; survival suggests accumulation/length tracking, breakage suggests order sensitivity; neither is semantic validation.",
                }
            )
        result_rows.sort(key=lambda row: abs(float(row["shuffled_position_mean_rho"] or 0.0)), reverse=True)
        append_event(events_path, {"event": "shuffle_scored", "features": len(result_rows), "surviving": surviving})

        results_path = args.out_dir / "shuffle_control_rhos.jsonl"
        write_jsonl(results_path, result_rows)
        summary = {
            "run_id": args.run_id,
            "status": "completed",
            "generated_at_utc": utc_now(),
            "layer": int(checkpoint["layer"]),
            "hidden_size": hidden_size,
            "dictionary_size": dictionary_size,
            "vector_rows": int(vectors.shape[0]),
            "drift_arm": args.drift_arm,
            "drift_rho_threshold": args.drift_rho_threshold,
            "drift_features_tested": len(result_rows),
            "surviving_shuffle": surviving,
            "broken_by_shuffle": len(result_rows) - surviving,
            "sae_projected": True,
            "model_behavior_ablation_scored": False,
            "vpd_parameter_ablation_scored": False,
            "claim_boundary": "Shuffled-turn-order control over SAE codes; activation-space only, undertrained micro-SAE, n=2 shuffled ladders.",
            "outputs": {
                "shuffle_control_rhos": str(results_path),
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
                "model_behavior_ablation_scored": False,
                "vpd_parameter_ablation_scored": False,
                "claim_boundary": "Shuffle control failed before usable claims.",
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
