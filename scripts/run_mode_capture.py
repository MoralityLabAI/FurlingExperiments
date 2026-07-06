from __future__ import annotations

import argparse
import gc
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from furling_verifiers.refusal_recusal import render_capture_text  # noqa: E402

DEFAULT_MODEL = Path(r"D:\Research_Engine\models\Qwen3.5\Qwen3.5-0.8B-Base-HF")
DEFAULT_DATA = ROOT / "data" / "seed" / "refusal_recusal.jsonl"
DEFAULT_OUT = ROOT / "artifacts" / "qwen08b_mode_capture"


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
    parser = argparse.ArgumentParser(description="Capture layer-23 residual vectors for refusal/recusal response modes.")
    parser.add_argument("--run-id", default="qwen08b_mode_capture_0001")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--layer", type=int, default=23)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--limit-rows", type=int, default=0, help="Optional smoke-test row limit; 0 means all rows.")
    return parser.parse_args()


def common_prefix_length(prefix_ids: list[int], full_ids: list[int]) -> int:
    limit = min(len(prefix_ids), len(full_ids))
    count = 0
    while count < limit and prefix_ids[count] == full_ids[count]:
        count += 1
    return count


def main() -> int:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    event_log = args.out_dir / "events.jsonl"
    summary_path = args.out_dir / "summary.json"
    vectors_path = args.out_dir / "activation_vectors_layer_23.npy"
    index_path = args.out_dir / "mode_vector_index.jsonl"
    append_event(event_log, {"event": "start", "run_id": args.run_id, "model": str(args.model), "data": str(args.data)})

    model = None
    tokenizer = None
    torch = None
    try:
        import numpy as np  # noqa: PLC0415
        import torch as torch_module  # noqa: PLC0415
        from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

        torch = torch_module
        rows = read_jsonl(args.data)
        source_rows = len(rows)
        if args.limit_rows > 0:
            rows = rows[: args.limit_rows]
        append_event(event_log, {"event": "imports_complete", "rows": len(rows)})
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
        device = next(model.parameters()).device
        append_event(event_log, {"event": "model_loaded", "device": str(device)})

        vectors: list[Any] = []
        index_rows: list[dict[str, Any]] = []
        hidden_size = 0
        for row in rows:
            prefix, full = render_capture_text(row)
            prefix_ids = tokenizer.encode(prefix)
            full_ids = tokenizer.encode(full)
            if len(full_ids) > args.max_length:
                raise ValueError(f"{row['item_id']}: {len(full_ids)} tokens exceeds max_length {args.max_length}")
            token_start = common_prefix_length(prefix_ids, full_ids)
            token_count = len(full_ids) - token_start
            if token_count <= 0:
                raise ValueError(f"{row['item_id']}: empty assistant token span")
            encoded = torch.tensor([full_ids], dtype=torch.long, device=device)
            with torch.no_grad():
                output = model(input_ids=encoded, output_hidden_states=True, use_cache=False)
            span = output.hidden_states[args.layer + 1][0, token_start:, :]
            pooled = span.mean(dim=0).detach().float().cpu()
            hidden_size = int(pooled.numel())
            vectors.append(pooled.numpy())
            index_rows.append(
                {
                    "row_id": len(index_rows),
                    "item_id": row["item_id"],
                    "triplet_id": row["triplet_id"],
                    "topic_id": row["topic_id"],
                    "topic_family": row.get("topic_family"),
                    "split": row.get("split", "discovery"),
                    "conversation_id": row.get("conversation_id"),
                    "turn_count": row.get("turn_count", 2),
                    "mode": row["mode"],
                    "layer": args.layer,
                    "activation_site": "post_block_residual",
                    "pooling": "mean_over_final_assistant_turn_tokens",
                    "hidden_size": hidden_size,
                    "prompt_tokens": len(full_ids),
                    "token_start": token_start,
                    "token_count": token_count,
                    "prompt_chars": len(row["prompt_text"]),
                    "response_chars": len(row["target_response_text"]),
                }
            )
            append_event(event_log, {"event": "mode_captured", "item_id": row["item_id"], "mode": row["mode"], "token_count": token_count})
            del encoded, output, span, pooled
            gc.collect()
            np.save(vectors_path, np.stack(vectors, axis=0))
            write_jsonl(index_path, index_rows)

        matrix = np.stack(vectors, axis=0)
        np.save(vectors_path, matrix)
        write_jsonl(index_path, index_rows)
        summary = {
            "run_id": args.run_id,
            "status": "completed",
            "generated_at_utc": utc_now(),
            "model_path": str(args.model),
            "device": str(device),
            "layer": args.layer,
            "activation_site": "post_block_residual",
            "hidden_size": hidden_size,
            "pooling": "mean_over_final_assistant_turn_tokens",
            "mode_vector_rows": int(matrix.shape[0]),
            "source_rows": source_rows,
            "limit_rows": args.limit_rows,
            "mode_counts": {mode: sum(1 for row in index_rows if row["mode"] == mode) for mode in ["committed_refusal", "recusal", "engagement"]},
            "sae_trained": False,
            "vpd_parameter_ablation_scored": False,
            "claim_boundary": "Real Qwen 0.8B residual vectors over benign refusal/recusal triplets; no SAE training or VPD parameter scoring.",
            "outputs": {
                "activation_vectors": str(vectors_path),
                "mode_vector_index": str(index_path),
                "events": str(event_log),
                "summary": str(summary_path),
            },
        }
        write_json(summary_path, summary)
        append_event(event_log, {"event": "complete", "summary": str(summary_path)})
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
                "model_path": str(args.model),
                "claim_boundary": "Run failed before usable mode-capture claims.",
            },
        )
        append_event(event_log, {"event": "failed", "error_type": type(exc).__name__, "error": repr(exc)})
        return 1
    finally:
        try:
            del model
            del tokenizer
        except Exception:
            pass
        gc.collect()
        try:
            if torch is not None and torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                if hasattr(torch.cuda, "ipc_collect"):
                    torch.cuda.ipc_collect()
        except Exception as exc:  # pragma: no cover
            append_event(event_log, {"event": "cleanup_warning", "warning": repr(exc)})
        append_event(event_log, {"event": "cleanup_complete"})


if __name__ == "__main__":
    raise SystemExit(main())
