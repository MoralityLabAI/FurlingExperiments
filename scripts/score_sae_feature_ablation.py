from __future__ import annotations

import argparse
import gc
import json
import re
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
FEATURE_RE = re.compile(r"sae_(\d+)$")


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


def feature_index(feature_id: str) -> int:
    match = FEATURE_RE.search(feature_id)
    if not match:
        raise ValueError(f"cannot parse feature index from {feature_id!r}")
    return int(match.group(1))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Score SAE activation-space feature suppression candidates.")
    parser.add_argument("--run-id", default="qwen08b_layer23_sae_ablation_score_0001")
    parser.add_argument("--vectors", type=Path, default=ROOT / "artifacts" / "qwen08b_activation_vector_capture" / "activation_vectors_layer_23.npy")
    parser.add_argument("--vector-index", type=Path, default=ROOT / "artifacts" / "qwen08b_activation_vector_capture" / "activation_vector_index.jsonl")
    parser.add_argument("--context", type=Path, default=ROOT / "data" / "seed" / "context_slices.jsonl")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "artifacts" / "qwen08b_layer23_micro_sae" / "checkpoints" / "step_0080.pt")
    parser.add_argument("--candidates", type=Path, default=ROOT / "artifacts" / "qwen08b_layer23_context_feature_join" / "vpd_feature_candidates.jsonl")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "artifacts" / "qwen08b_layer23_sae_ablation_score")
    parser.add_argument("--top-per-hypothesis", type=int, default=3)
    parser.add_argument("--chunk-size", type=int, default=256)
    return parser.parse_args()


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
            "top_per_hypothesis": args.top_per_hypothesis,
            "chunk_size": args.chunk_size,
        },
    )

    torch = None
    try:
        import numpy as np  # noqa: PLC0415
        import torch as torch_module  # noqa: PLC0415

        torch = torch_module
        contexts = {str(row["slice_id"]): row for row in read_jsonl(args.context)}
        vector_index_rows = read_jsonl(args.vector_index)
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

        code_chunks = []
        recon_chunks = []
        for start in range(0, vectors.shape[0], args.chunk_size):
            stop = min(start + args.chunk_size, vectors.shape[0])
            batch = torch.from_numpy(vectors[start:stop])
            normalized = (batch - mean) / std
            codes = torch.relu(torch.nn.functional.linear(normalized, encoder_weight, encoder_bias))
            recon = torch.nn.functional.linear(codes, decoder_weight)
            code_chunks.append(codes.cpu())
            recon_chunks.append(recon.cpu())
            append_event(events_path, {"event": "encode_chunk", "start": start, "stop": stop})
        codes = torch.cat(code_chunks, dim=0)
        recon = torch.cat(recon_chunks, dim=0)

        candidate_by_hypothesis: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in candidate_rows:
            if int(row["rank"]) < args.top_per_hypothesis:
                candidate_by_hypothesis[str(row["vpd_probe_hypothesis"])].append(row)

        scored_rows: list[dict[str, Any]] = []
        intervention_rows: list[dict[str, Any]] = []
        for hypothesis, rows in sorted(candidate_by_hypothesis.items()):
            positive_slice_ids = {slice_id for slice_id, context in contexts.items() if hypothesis in context["vpd_probe_hypotheses"]}
            for row in rows:
                fidx = feature_index(str(row["feature_id"]))
                if fidx >= dictionary_size:
                    raise ValueError(f"feature index {fidx} outside dictionary size {dictionary_size}")
                decoder_direction = decoder_weight[:, fidx]
                decoder_direction_norm = float(torch.linalg.vector_norm(decoder_direction).item())
                per_slice_effects: list[dict[str, Any]] = []
                for index_row in vector_index_rows:
                    slice_id = str(index_row["slice_id"])
                    start = int(index_row["vector_start"])
                    stop = start + int(index_row["vector_count"])
                    slice_codes = codes[start:stop]
                    slice_recon = recon[start:stop]
                    code_values = slice_codes[:, fidx]
                    ablated_recon = slice_recon - code_values[:, None] * decoder_direction[None, :]
                    delta = slice_recon - ablated_recon
                    mean_delta_l2 = float(torch.linalg.vector_norm(delta, dim=1).mean().item())
                    mean_code = float(code_values.mean().item())
                    active_fraction = float((code_values > 0).float().mean().item())
                    context = contexts[slice_id]
                    per_slice_effects.append(
                        {
                            "run_id": args.run_id,
                            "vpd_probe_hypothesis": hypothesis,
                            "feature_id": row["feature_id"],
                            "feature_index": fidx,
                            "slice_id": slice_id,
                            "segment_id": index_row["segment_id"],
                            "tier": context["tier"],
                            "marker_kind": context["marker_kind"],
                            "slice_has_hypothesis": slice_id in positive_slice_ids,
                            "mean_code": round(mean_code, 8),
                            "active_fraction": round(active_fraction, 8),
                            "mean_reconstruction_delta_l2": round(mean_delta_l2, 8),
                            "decoder_direction_norm": round(decoder_direction_norm, 8),
                            "claim_boundary": "SAE activation-space suppression score only; no model-behavior or parameter VPD ablation.",
                        }
                    )
                positive = [item for item in per_slice_effects if item["slice_has_hypothesis"]]
                negative = [item for item in per_slice_effects if not item["slice_has_hypothesis"]]
                pos_effect = float(np.mean([item["mean_reconstruction_delta_l2"] for item in positive])) if positive else 0.0
                neg_effect = float(np.mean([item["mean_reconstruction_delta_l2"] for item in negative])) if negative else 0.0
                pos_code = float(np.mean([item["mean_code"] for item in positive])) if positive else 0.0
                neg_code = float(np.mean([item["mean_code"] for item in negative])) if negative else 0.0
                scored_rows.append(
                    {
                        "run_id": args.run_id,
                        "vpd_probe_hypothesis": hypothesis,
                        "feature_id": row["feature_id"],
                        "feature_index": fidx,
                        "candidate_rank": int(row["rank"]),
                        "positive_slice_count": len(positive),
                        "negative_slice_count": len(negative),
                        "positive_mean_delta_l2": round(pos_effect, 8),
                        "negative_mean_delta_l2": round(neg_effect, 8),
                        "signed_effect_separation": round(pos_effect - neg_effect, 8),
                        "positive_mean_code": round(pos_code, 8),
                        "negative_mean_code": round(neg_code, 8),
                        "signed_code_separation": round(pos_code - neg_code, 8),
                        "decoder_direction_norm": round(decoder_direction_norm, 8),
                        "recommended_next_test": "model-hook residual intervention then VPD parameter-subset comparison",
                        "claim_boundary": "Activation-space ablation score only; not causal model behavior and not parameter VPD.",
                    }
                )
                intervention_rows.extend(per_slice_effects)

        scored_rows.sort(key=lambda item: abs(float(item["signed_effect_separation"])), reverse=True)
        score_path = args.out_dir / "sae_feature_ablation_scores.jsonl"
        slice_path = args.out_dir / "sae_feature_ablation_by_slice.jsonl"
        write_jsonl(score_path, scored_rows)
        write_jsonl(slice_path, intervention_rows)
        summary = {
            "run_id": args.run_id,
            "status": "completed",
            "generated_at_utc": utc_now(),
            "layer": int(checkpoint["layer"]),
            "hidden_size": hidden_size,
            "dictionary_size": dictionary_size,
            "vector_rows": int(vectors.shape[0]),
            "context_slice_count": len(contexts),
            "candidate_features_scored": len(scored_rows),
            "slice_ablation_rows": len(intervention_rows),
            "top_per_hypothesis": args.top_per_hypothesis,
            "activation_ablation_scored": True,
            "model_behavior_ablation_scored": False,
            "vpd_parameter_ablation_scored": False,
            "claim_boundary": "SAE feature suppression scored in activation space; no model-behavior or parameter VPD ablation.",
            "outputs": {
                "sae_feature_ablation_scores": str(score_path),
                "sae_feature_ablation_by_slice": str(slice_path),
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
                "activation_ablation_scored": False,
                "model_behavior_ablation_scored": False,
                "vpd_parameter_ablation_scored": False,
                "claim_boundary": "Activation ablation scoring failed before usable claims.",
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
