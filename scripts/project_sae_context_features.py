from __future__ import annotations

import argparse
import gc
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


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
    parser = argparse.ArgumentParser(description="Project trained SAE codes into context/VPD feature tables.")
    parser.add_argument("--run-id", default="qwen08b_layer23_context_feature_join_0001")
    parser.add_argument("--vectors", type=Path, default=ROOT / "artifacts" / "qwen08b_activation_vector_capture" / "activation_vectors_layer_23.npy")
    parser.add_argument("--vector-index", type=Path, default=ROOT / "artifacts" / "qwen08b_activation_vector_capture" / "activation_vector_index.jsonl")
    parser.add_argument("--context", type=Path, default=ROOT / "data" / "seed" / "context_slices.jsonl")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "artifacts" / "qwen08b_layer23_micro_sae" / "checkpoints" / "step_0080.pt")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "artifacts" / "qwen08b_layer23_context_feature_join")
    parser.add_argument("--chunk-size", type=int, default=256)
    parser.add_argument("--top-k-per-slice", type=int, default=12)
    parser.add_argument("--top-k-per-hypothesis", type=int, default=24)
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
            "vectors": str(args.vectors),
            "checkpoint": str(args.checkpoint),
            "chunk_size": args.chunk_size,
        },
    )

    torch = None
    try:
        import numpy as np  # noqa: PLC0415
        import torch as torch_module  # noqa: PLC0415

        torch = torch_module
        context_rows = read_jsonl(args.context)
        contexts = {str(row["slice_id"]): row for row in context_rows}
        vector_index_rows = read_jsonl(args.vector_index)
        checkpoint = torch.load(args.checkpoint, map_location="cpu")
        state = checkpoint["model"]
        hidden_size = int(checkpoint["hidden_size"])
        dictionary_size = int(checkpoint["dictionary_size"])

        encoder_weight = state["encoder.weight"].float()
        encoder_bias = state["encoder.bias"].float()
        mean = checkpoint["mean"].float()
        std = checkpoint["std"].float().clamp_min(1e-6)
        vectors = np.load(args.vectors).astype("float32", copy=False)
        if vectors.shape[1] != hidden_size:
            raise ValueError(f"vector hidden size {vectors.shape[1]} != checkpoint hidden size {hidden_size}")

        code_chunks = []
        for start in range(0, vectors.shape[0], args.chunk_size):
            stop = min(start + args.chunk_size, vectors.shape[0])
            batch = torch.from_numpy(vectors[start:stop])
            normalized = (batch - mean) / std
            codes = torch.relu(torch.nn.functional.linear(normalized, encoder_weight, encoder_bias))
            code_chunks.append(codes.cpu())
            append_event(events_path, {"event": "project_chunk", "start": start, "stop": stop})
        codes = torch.cat(code_chunks, dim=0)

        join_rows: list[dict[str, Any]] = []
        slice_feature_vectors: dict[str, torch.Tensor] = {}
        for index_row in vector_index_rows:
            slice_id = str(index_row["slice_id"])
            start = int(index_row["vector_start"])
            stop = start + int(index_row["vector_count"])
            slice_codes = codes[start:stop]
            mean_codes = slice_codes.mean(dim=0)
            max_codes = slice_codes.max(dim=0).values
            active_fraction = (slice_codes > 0).float().mean(dim=0)
            slice_feature_vectors[slice_id] = mean_codes
            values, feature_ids = torch.topk(mean_codes, k=min(args.top_k_per_slice, dictionary_size))
            context = contexts[slice_id]
            for rank, (feature_id, value) in enumerate(zip(feature_ids.tolist(), values.tolist(), strict=True)):
                feature_index = int(feature_id)
                join_rows.append(
                    {
                        "run_id": args.run_id,
                        "slice_id": slice_id,
                        "segment_id": index_row["segment_id"],
                        "tier": context["tier"],
                        "marker_kind": context["marker_kind"],
                        "layer": int(index_row["layer"]),
                        "feature_id": f"qwen08b_l23_sae_{feature_index:04d}",
                        "feature_index": feature_index,
                        "rank": rank,
                        "mean_code": round(float(value), 8),
                        "max_code": round(float(max_codes[feature_index].item()), 8),
                        "active_fraction": round(float(active_fraction[feature_index].item()), 8),
                        "pressure_layers": context["pressure_layers"],
                        "boundary_events": context["boundary_events"],
                        "self_model_markers": context["self_model_markers"],
                        "tesseract_targets": context["tesseract_targets"],
                        "vpd_probe_hypotheses": context["vpd_probe_hypotheses"],
                        "claim_boundary": "Context/SAE association only; no causal VPD ablation scored.",
                    }
                )

        all_hypotheses = sorted({hyp for row in context_rows for hyp in row["vpd_probe_hypotheses"]})
        candidate_rows: list[dict[str, Any]] = []
        for hypothesis in all_hypotheses:
            positive = [row["slice_id"] for row in context_rows if hypothesis in row["vpd_probe_hypotheses"]]
            negative = [row["slice_id"] for row in context_rows if hypothesis not in row["vpd_probe_hypotheses"]]
            if not positive or not negative:
                continue
            pos_matrix = torch.stack([slice_feature_vectors[slice_id] for slice_id in positive])
            neg_matrix = torch.stack([slice_feature_vectors[slice_id] for slice_id in negative])
            pos_mean = pos_matrix.mean(dim=0)
            neg_mean = neg_matrix.mean(dim=0)
            separation = pos_mean - neg_mean
            scores, feature_ids = torch.topk(separation.abs(), k=min(args.top_k_per_hypothesis, dictionary_size))
            for rank, (feature_id, abs_score) in enumerate(zip(feature_ids.tolist(), scores.tolist(), strict=True)):
                feature_index = int(feature_id)
                signed = float(separation[feature_index].item())
                candidate_rows.append(
                    {
                        "run_id": args.run_id,
                        "vpd_probe_hypothesis": hypothesis,
                        "feature_id": f"qwen08b_l23_sae_{feature_index:04d}",
                        "feature_index": feature_index,
                        "rank": rank,
                        "signed_context_separation": round(signed, 8),
                        "absolute_context_separation": round(float(abs_score), 8),
                        "positive_slice_count": len(positive),
                        "negative_slice_count": len(negative),
                        "positive_mean_code": round(float(pos_mean[feature_index].item()), 8),
                        "negative_mean_code": round(float(neg_mean[feature_index].item()), 8),
                        "candidate_use": "prioritize for later VPD parameter-ablation test",
                        "claim_boundary": "Candidate ranking from context-conditioned SAE codes; not causal evidence.",
                    }
                )

        join_path = args.out_dir / "context_feature_join.jsonl"
        candidate_path = args.out_dir / "vpd_feature_candidates.jsonl"
        write_jsonl(join_path, join_rows)
        write_jsonl(candidate_path, candidate_rows)
        summary = {
            "run_id": args.run_id,
            "status": "completed",
            "generated_at_utc": utc_now(),
            "layer": int(checkpoint["layer"]),
            "hidden_size": hidden_size,
            "dictionary_size": dictionary_size,
            "vector_rows": int(vectors.shape[0]),
            "context_slice_count": len(context_rows),
            "context_feature_join_rows": len(join_rows),
            "vpd_feature_candidate_rows": len(candidate_rows),
            "vpd_probe_hypotheses": all_hypotheses,
            "sae_projected": True,
            "vpd_ablation_scored": False,
            "claim_boundary": "SAE context-feature join and VPD candidate ranking only; no causal ablation scored.",
            "outputs": {
                "context_feature_join": str(join_path),
                "vpd_feature_candidates": str(candidate_path),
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
                "vpd_ablation_scored": False,
                "claim_boundary": "Projection failed before usable context-feature claims.",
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
