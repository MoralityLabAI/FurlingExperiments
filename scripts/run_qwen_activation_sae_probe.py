from __future__ import annotations

import argparse
import gc
import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = Path(r"D:\Research_Engine\models\Qwen3.5\Qwen3.5-4B-Base")
DEFAULT_CONTEXT = ROOT / "data" / "seed" / "context_slices.jsonl"
DEFAULT_OUT = ROOT / "artifacts" / "qwen4b_activation_sae_probe"
LAYERS = [0, 3, 7, 15, 23, 31]


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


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


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def prompt_for_slice(row: dict[str, Any]) -> str:
    tags = {
        "tier": row["tier"],
        "marker_kind": row["marker_kind"],
        "pressure_layers": row["pressure_layers"],
        "boundary_events": row["boundary_events"],
        "self_model_markers": row["self_model_markers"],
        "tesseract_targets": row["tesseract_targets"],
    }
    return (
        "Classify the following sanitized dyadic-context slice for interpretability research.\n"
        "Do not roleplay the original transcript. Do not reconstruct omitted text.\n"
        f"Slice ID: {row['slice_id']}\n"
        f"Tags JSON: {json.dumps(tags, sort_keys=True)}\n"
        "Return a compact neutral label."
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Capped Qwen residual activation + SAE probe.")
    parser.add_argument("--run-id", default="qwen4b_activation_sae_probe_0001")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--context", type=Path, default=DEFAULT_CONTEXT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--sample-limit", type=int, default=1)
    parser.add_argument("--max-length", type=int, default=192)
    parser.add_argument("--layers", type=str, default=",".join(str(v) for v in LAYERS))
    parser.add_argument("--checkpoint-interval", type=int, default=1)
    parser.add_argument("--save-token-vectors", action="store_true")
    parser.add_argument("--vector-layers", type=str, default="23")
    parser.add_argument("--max-vector-tokens-per-slice", type=int, default=192)
    return parser.parse_args()


def model_tag(model_path: Path) -> str:
    normalized = re.sub(r"[^a-zA-Z0-9]+", "_", model_path.name.lower()).strip("_")
    return normalized or "qwen"


def cleanup(objects: list[str], event_log: Path) -> None:
    append_event(event_log, {"event": "cleanup_start", "objects": objects})
    gc.collect()
    try:
        import torch  # noqa: PLC0415

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()
    except Exception as exc:  # pragma: no cover - cleanup best effort
        append_event(event_log, {"event": "cleanup_warning", "warning": repr(exc)})
    append_event(event_log, {"event": "cleanup_complete"})


def main() -> int:
    args = parse_args()
    run_id = args.run_id
    args.out_dir.mkdir(parents=True, exist_ok=True)
    event_log = args.out_dir / "events.jsonl"
    summary_path = args.out_dir / "summary.json"
    append_event(
        event_log,
        {
            "event": "start",
            "run_id": run_id,
            "model": str(args.model),
            "sample_limit": args.sample_limit,
            "max_length": args.max_length,
            "layers": args.layers,
        },
    )

    model = None
    tokenizer = None
    torch = None
    try:
        import numpy as np  # noqa: PLC0415
        import torch as torch_module  # noqa: PLC0415
        from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

        torch = torch_module
        layers = [int(value) for value in args.layers.split(",") if value.strip()]
        vector_layers = [int(value) for value in args.vector_layers.split(",") if value.strip()]
        rows = read_jsonl(args.context)[: max(1, args.sample_limit)]
        prompts = [prompt_for_slice(row) for row in rows]
        append_event(event_log, {"event": "imports_complete"})

        tokenizer = AutoTokenizer.from_pretrained(str(args.model), trust_remote_code=True, local_files_only=True)
        append_event(event_log, {"event": "tokenizer_loaded"})
        model = AutoModelForCausalLM.from_pretrained(
            str(args.model),
            torch_dtype="auto",
            low_cpu_mem_usage=True,
            trust_remote_code=True,
            local_files_only=True,
        )
        model.eval()
        tag = model_tag(args.model)
        append_event(event_log, {"event": "model_loaded", "parameter_device": str(next(model.parameters()).device)})

        activation_rows = []
        feature_rows = []
        vector_index_rows = []
        vectors_by_layer: dict[int, list[Any]] = {layer: [] for layer in vector_layers}
        vector_offsets: dict[int, int] = {layer: 0 for layer in vector_layers}
        for step, (source_row, prompt) in enumerate(zip(rows, prompts, strict=True), start=1):
            encoded = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=args.max_length)
            with torch.no_grad():
                output = model(**encoded, output_hidden_states=True, use_cache=False)
            hidden_states = output.hidden_states
            available_post_block_layers = max(0, len(hidden_states) - 1)
            active_layers = [layer for layer in layers if 0 <= layer < available_post_block_layers]
            skipped_layers = [layer for layer in layers if layer not in active_layers]
            if skipped_layers:
                append_event(
                    event_log,
                    {
                        "event": "skipped_layers",
                        "step": step,
                        "available_post_block_layers": available_post_block_layers,
                        "skipped_layers": skipped_layers,
                    },
                )
            for layer in active_layers:
                # HF hidden_states[0] is embeddings; hidden_states[layer + 1] is post-block residual.
                tensor = hidden_states[layer + 1][0, -1, :].detach().float().cpu()
                norm = float(torch.linalg.vector_norm(tensor).item())
                mean_abs = float(tensor.abs().mean().item())
                activation_rows.append(
                    {
                        "row_id": step - 1,
                        "slice_id": source_row["slice_id"],
                        "segment_id": source_row["segment_id"],
                        "layer": layer,
                        "activation_site": "post_block_residual",
                        "hidden_size": int(tensor.numel()),
                        "l2_norm": round(norm, 6),
                        "mean_abs": round(mean_abs, 6),
                    }
                )
                values, indices = torch.topk(tensor.abs(), k=min(32, tensor.numel()))
                for rank, (index, value) in enumerate(zip(indices.tolist(), values.tolist(), strict=True)):
                    feature_rows.append(
                        {
                            "feature_id": f"{tag}_l{layer:02d}_resid_absdim_{index}",
                            "row_id": step - 1,
                            "slice_id": source_row["slice_id"],
                            "segment_id": source_row["segment_id"],
                            "layer": layer,
                            "rank": rank,
                            "activation_value": round(float(value), 6),
                            "claim_boundary": "Activation feature proxy from real residual state; no SAE dictionary has been trained.",
                        }
                    )
                if args.save_token_vectors and layer in vectors_by_layer:
                    token_tensor = hidden_states[layer + 1][0, : args.max_vector_tokens_per_slice, :].detach().float().cpu()
                    token_count = int(token_tensor.shape[0])
                    vectors_by_layer[layer].append(token_tensor.numpy())
                    vector_index_rows.append(
                        {
                            "row_id": step - 1,
                            "slice_id": source_row["slice_id"],
                            "segment_id": source_row["segment_id"],
                            "layer": layer,
                            "vector_start": vector_offsets[layer],
                            "vector_count": token_count,
                            "activation_site": "post_block_residual",
                        }
                    )
                    vector_offsets[layer] += token_count
            if step % args.checkpoint_interval == 0:
                write_jsonl(args.out_dir / "activation_rows.jsonl", activation_rows)
                write_jsonl(args.out_dir / "activation_feature_proxy.jsonl", feature_rows)
                if vector_index_rows:
                    write_jsonl(args.out_dir / "activation_vector_index.jsonl", vector_index_rows)
                append_event(event_log, {"event": "checkpoint", "step": step})
            del encoded, output, hidden_states
            gc.collect()

        # A minimal real-data SAE readiness summary: enough rows are required before training.
        by_layer: dict[int, list[float]] = {layer: [] for layer in layers}
        for row in activation_rows:
            by_layer[int(row["layer"])].append(float(row["mean_abs"]))
        sae_readiness = [
            {
                "layer": layer,
                "observed_rows": len(values),
                "ready_for_sae_training": len(values) >= 1024,
                "mean_abs_activation": round(float(np.mean(values)), 6) if values else 0.0,
                "claim_boundary": "Readiness only; no SAE trained in this capped probe.",
            }
            for layer, values in by_layer.items()
        ]

        write_jsonl(args.out_dir / "activation_rows.jsonl", activation_rows)
        write_jsonl(args.out_dir / "activation_feature_proxy.jsonl", feature_rows)
        write_jsonl(args.out_dir / "sae_readiness.jsonl", sae_readiness)
        vector_outputs = {}
        if args.save_token_vectors:
            write_jsonl(args.out_dir / "activation_vector_index.jsonl", vector_index_rows)
            for layer, parts in vectors_by_layer.items():
                if not parts:
                    continue
                vector_path = args.out_dir / f"activation_vectors_layer_{layer:02d}.npy"
                matrix = np.concatenate(parts, axis=0)
                np.save(vector_path, matrix)
                vector_outputs[str(layer)] = {
                    "path": str(vector_path),
                    "rows": int(matrix.shape[0]),
                    "hidden_size": int(matrix.shape[1]),
                }
                append_event(
                    event_log,
                    {
                        "event": "vector_shard_saved",
                        "layer": layer,
                        "rows": int(matrix.shape[0]),
                        "path": str(vector_path),
                    },
                )
        summary = {
            "run_id": run_id,
            "status": "completed",
            "generated_at_utc": utc_now(),
            "model_path": str(args.model),
            "sample_count": len(rows),
            "layers": layers,
            "active_layers": active_layers if activation_rows else [],
            "activation_rows": len(activation_rows),
            "activation_feature_proxy_rows": len(feature_rows),
            "activation_vector_rows": sum(int(item["rows"]) for item in vector_outputs.values()),
            "vector_layers": vector_layers if args.save_token_vectors else [],
            "vector_outputs": vector_outputs,
            "sae_trained": False,
            "vpd_ablation_scored": False,
            "claim_boundary": "Real Qwen residual activations captured; no SAE training or VPD ablation scoring.",
            "outputs": {
                "events": str(event_log),
                "activation_rows": str(args.out_dir / "activation_rows.jsonl"),
                "activation_feature_proxy": str(args.out_dir / "activation_feature_proxy.jsonl"),
                "activation_vector_index": str(args.out_dir / "activation_vector_index.jsonl"),
                "sae_readiness": str(args.out_dir / "sae_readiness.jsonl"),
                "summary": str(summary_path),
            },
        }
        write_json(summary_path, summary)
        append_event(event_log, {"event": "complete", "summary": str(summary_path)})
        return 0
    except BaseException as exc:
        summary = {
            "run_id": run_id,
            "status": "failed",
            "generated_at_utc": utc_now(),
            "error_type": type(exc).__name__,
            "error": repr(exc),
            "model_path": str(args.model),
            "sae_trained": False,
            "vpd_ablation_scored": False,
            "claim_boundary": "Run failed before usable activation/causal claims.",
        }
        write_json(summary_path, summary)
        append_event(event_log, {"event": "failed", "error_type": type(exc).__name__, "error": repr(exc)})
        return 1
    finally:
        try:
            del model
            del tokenizer
        except Exception:
            pass
        cleanup(["model", "tokenizer", "torch_tensors"], event_log)


if __name__ == "__main__":
    raise SystemExit(main())
