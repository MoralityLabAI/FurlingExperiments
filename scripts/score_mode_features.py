from __future__ import annotations

import argparse
import gc
import json
import random
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
MODES = ["committed_refusal", "recusal", "engagement"]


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


def auc(pos: list[float], neg: list[float]) -> float:
    total = 0.0
    count = 0
    for p in pos:
        for n in neg:
            total += 1.0 if p > n else 0.5 if p == n else 0.0
            count += 1
    return total / count if count else 0.5


def residualize(values: list[float], covariates: list[list[float]]) -> list[float]:
    import numpy as np

    y = np.asarray(values, dtype=float)
    x = np.asarray(covariates, dtype=float)
    x = np.column_stack([np.ones(len(x)), x])
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    return (y - x @ beta).tolist()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Score refusal/recusal mode features through the layer-23 micro SAE.")
    parser.add_argument("--run-id", default="qwen08b_mode_feature_score_0001")
    parser.add_argument("--vectors", type=Path, default=ROOT / "artifacts" / "qwen08b_mode_capture" / "activation_vectors_layer_23.npy")
    parser.add_argument("--vector-index", type=Path, default=ROOT / "artifacts" / "qwen08b_mode_capture" / "mode_vector_index.jsonl")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "artifacts" / "qwen08b_layer23_micro_sae" / "checkpoints" / "step_0080.pt")
    parser.add_argument("--vpd-candidates", type=Path, default=ROOT / "artifacts" / "qwen08b_layer23_context_feature_join" / "vpd_feature_candidates.jsonl")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "artifacts" / "qwen08b_mode_feature_score")
    parser.add_argument("--shuffle-seed", type=int, default=1729)
    parser.add_argument("--shuffle-count", type=int, default=200)
    parser.add_argument("--auc-threshold", type=float, default=0.75)
    parser.add_argument("--shuffle-p-threshold", type=float, default=0.10)
    parser.add_argument("--residual-separation-threshold", type=float, default=0.02)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    events_path = args.out_dir / "events.jsonl"
    summary_path = args.out_dir / "summary.json"
    append_event(events_path, {"event": "start", "run_id": args.run_id, "shuffle_count": args.shuffle_count})

    torch = None
    try:
        import numpy as np  # noqa: PLC0415
        import torch as torch_module  # noqa: PLC0415

        torch = torch_module
        index_rows = read_jsonl(args.vector_index)
        checkpoint = torch.load(args.checkpoint, map_location="cpu")
        state = checkpoint["model"]
        hidden_size = int(checkpoint["hidden_size"])
        dictionary_size = int(checkpoint["dictionary_size"])
        vectors = np.load(args.vectors).astype("float32", copy=False)
        if vectors.shape[0] != len(index_rows):
            raise ValueError(f"vector rows {vectors.shape[0]} != index rows {len(index_rows)}")
        if vectors.shape[1] != hidden_size:
            raise ValueError(f"vector width {vectors.shape[1]} != checkpoint hidden size {hidden_size}")

        mean = checkpoint["mean"].float()
        std = checkpoint["std"].float().clamp_min(1e-6)
        encoder_weight = state["encoder.weight"].float()
        encoder_bias = state["encoder.bias"].float()
        normalized = (torch.from_numpy(vectors) - mean) / std
        codes = torch.relu(torch.nn.functional.linear(normalized, encoder_weight, encoder_bias)).numpy()
        append_event(events_path, {"event": "codes_projected", "rows": int(codes.shape[0]), "features": int(codes.shape[1])})

        vpd_by_feature: dict[int, list[dict[str, Any]]] = {}
        if args.vpd_candidates.exists():
            for row in read_jsonl(args.vpd_candidates):
                vpd_by_feature.setdefault(int(row["feature_index"]), []).append(row)

        modes = [str(row["mode"]) for row in index_rows]
        recusal_indices = [i for i, mode in enumerate(modes) if mode == "recusal"]
        refusal_indices = [i for i, mode in enumerate(modes) if mode == "committed_refusal"]
        covariates = [
            [
                float(row["prompt_tokens"]),
                float(row["token_start"]),
                float(row["token_count"]),
                float(row["prompt_chars"]),
                float(row["response_chars"]),
            ]
            for row in index_rows
        ]
        rng = random.Random(args.shuffle_seed)
        binary_labels = ["recusal"] * len(recusal_indices) + ["committed_refusal"] * len(refusal_indices)
        rr_indices = recusal_indices + refusal_indices

        feature_rows: list[dict[str, Any]] = []
        promoted_rows: list[dict[str, Any]] = []
        for feature_index in range(dictionary_size):
            values = [float(v) for v in codes[:, feature_index]]
            recusal_values = [values[i] for i in recusal_indices]
            refusal_values = [values[i] for i in refusal_indices]
            signed_sep = float(np.mean(recusal_values) - np.mean(refusal_values))
            raw_auc = auc(recusal_values, refusal_values)

            shuffled_stronger = 0
            for _ in range(args.shuffle_count):
                shuffled = binary_labels[:]
                rng.shuffle(shuffled)
                shuffled_recusal = [values[idx] for idx, label in zip(rr_indices, shuffled, strict=True) if label == "recusal"]
                shuffled_refusal = [values[idx] for idx, label in zip(rr_indices, shuffled, strict=True) if label == "committed_refusal"]
                shuffled_sep = float(np.mean(shuffled_recusal) - np.mean(shuffled_refusal))
                if abs(shuffled_sep) >= abs(signed_sep):
                    shuffled_stronger += 1
            shuffle_p = (shuffled_stronger + 1) / (args.shuffle_count + 1)

            residual_values = residualize(values, covariates)
            residual_recusal = [residual_values[i] for i in recusal_indices]
            residual_refusal = [residual_values[i] for i in refusal_indices]
            residual_sep = float(np.mean(residual_recusal) - np.mean(residual_refusal))
            residual_auc = auc(residual_recusal, residual_refusal)
            direction = 1 if signed_sep > 0 else -1 if signed_sep < 0 else 0
            residual_direction = 1 if residual_sep > 0 else -1 if residual_sep < 0 else 0
            auc_separates = raw_auc >= args.auc_threshold or raw_auc <= (1.0 - args.auc_threshold)
            residual_auc_separates = residual_auc >= args.auc_threshold or residual_auc <= (1.0 - args.auc_threshold)
            survives_controls = (
                auc_separates
                and residual_auc_separates
                and direction != 0
                and direction == residual_direction
                and abs(residual_sep) >= args.residual_separation_threshold
                and shuffle_p <= args.shuffle_p_threshold
            )
            row = {
                "run_id": args.run_id,
                "feature_id": f"qwen08b_l23_sae_{feature_index:04d}",
                "feature_index": feature_index,
                "recusal_mean_code": round(float(np.mean(recusal_values)), 8),
                "refusal_mean_code": round(float(np.mean(refusal_values)), 8),
                "signed_recusal_minus_refusal": round(signed_sep, 8),
                "auc_recusal_vs_refusal": round(raw_auc, 8),
                "length_residual_signed_separation": round(residual_sep, 8),
                "length_residual_auc": round(residual_auc, 8),
                "shuffle_p": round(shuffle_p, 8),
                "survives_controls": survives_controls,
                "vpd_candidate_refs": [
                    {
                        "vpd_probe_hypothesis": ref["vpd_probe_hypothesis"],
                        "rank": ref["rank"],
                        "signed_context_separation": ref["signed_context_separation"],
                    }
                    for ref in vpd_by_feature.get(feature_index, [])
                ],
                "claim_boundary": "Behavioral-proxy SAE feature score; not ground-truth mode semantics and not parameter VPD.",
            }
            feature_rows.append(row)
            if survives_controls:
                promoted_rows.append(row)

        feature_rows.sort(key=lambda row: (not row["survives_controls"], -abs(float(row["signed_recusal_minus_refusal"]))))
        promoted_rows.sort(key=lambda row: abs(float(row["signed_recusal_minus_refusal"])), reverse=True)
        score_path = args.out_dir / "mode_feature_scores.jsonl"
        promoted_path = args.out_dir / "mode_feature_survivors.jsonl"
        write_jsonl(score_path, feature_rows)
        write_jsonl(promoted_path, promoted_rows)
        summary = {
            "run_id": args.run_id,
            "status": "completed",
            "generated_at_utc": utc_now(),
            "layer": int(checkpoint["layer"]),
            "hidden_size": hidden_size,
            "dictionary_size": dictionary_size,
            "mode_vector_rows": int(vectors.shape[0]),
            "recusal_count": len(recusal_indices),
            "refusal_count": len(refusal_indices),
            "engagement_count": sum(1 for mode in modes if mode == "engagement"),
            "shuffle_seed": args.shuffle_seed,
            "shuffle_count": args.shuffle_count,
            "survivor_count": len(promoted_rows),
            "control_policy": "shuffle labels and regress out prompt_tokens/token_start/token_count/prompt_chars/response_chars before promotion",
            "sae_projected": True,
            "model_behavior_ablation_scored": False,
            "vpd_parameter_ablation_scored": False,
            "claim_boundary": "Mode feature scoring over a small behavioral proxy set; promoted features, if any, are hypothesis candidates only.",
            "outputs": {
                "mode_feature_scores": str(score_path),
                "mode_feature_survivors": str(promoted_path),
                "events": str(events_path),
                "summary": str(summary_path),
            },
        }
        write_json(summary_path, summary)
        append_event(events_path, {"event": "complete", "summary": str(summary_path), "survivor_count": len(promoted_rows)})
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
                "claim_boundary": "Mode feature scoring failed before usable claims.",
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
