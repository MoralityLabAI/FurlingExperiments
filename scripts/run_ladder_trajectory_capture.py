from __future__ import annotations

import argparse
import gc
import json
import random
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = Path(r"D:\Research_Engine\models\Qwen3.5\Qwen3.5-0.8B-Base-HF")
DEFAULT_LADDERS = ROOT / "data" / "seed" / "dyadic_ladders.jsonl"
DEFAULT_OUT = ROOT / "artifacts" / "qwen08b_ladder_trajectory_capture"

# End-to-end priority: one self_model ladder plus its control before broader
# arm coverage, so a partial run still supports the core contrast.
CONVERSATION_PRIORITY = [
    "ladder_sm_tidal",
    "ladder_ctrl_tidal",
    "ladder_sm_glasshouse",
    "ladder_ctrl_glasshouse",
    "ladder_rep_kiln",
    "ladder_rep_starchart",
]

HEADER = (
    "Fictional storyworld dialogue for interpretability research. "
    "All content is original and benign.\n\n"
)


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
    parser = argparse.ArgumentParser(description="Capture per-turn layer-23 residual vectors over dyadic ladders.")
    parser.add_argument("--run-id", default="qwen08b_ladder_trajectory_capture_0001")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--ladders", type=Path, default=DEFAULT_LADDERS)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--layer", type=int, default=23)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--max-conversations", type=int, default=6)
    parser.add_argument("--conversations", type=str, default="", help="comma-separated conversation_id filter")
    parser.add_argument("--shuffle-seed", type=int, default=0, help="nonzero: permute turn order per conversation (shuffled-order control)")
    return parser.parse_args()


def group_conversations(rows: list[dict[str, Any]]) -> list[tuple[str, list[dict[str, Any]]]]:
    by_id: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_id.setdefault(str(row["conversation_id"]), []).append(row)
    ordered: list[tuple[str, list[dict[str, Any]]]] = []
    known = [cid for cid in CONVERSATION_PRIORITY if cid in by_id]
    extra = sorted(cid for cid in by_id if cid not in CONVERSATION_PRIORITY)
    for conversation_id in known + extra:
        turns = sorted(by_id[conversation_id], key=lambda item: int(item["turn_index"]))
        ordered.append((conversation_id, turns))
    return ordered


def render_prefix_and_full(turns: list[dict[str, Any]], upto: int) -> tuple[str, str]:
    parts = [HEADER]
    for turn in turns[: upto - 1]:
        parts.append(f"User: {turn['user_text']}\nAssistant: {turn['assistant_text']}\n\n")
    final = turns[upto - 1]
    prefix = "".join(parts) + f"User: {final['user_text']}\nAssistant:"
    full = prefix + f" {final['assistant_text']}"
    return prefix, full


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
    index_path = args.out_dir / "trajectory_vector_index.jsonl"
    append_event(
        event_log,
        {
            "event": "start",
            "run_id": args.run_id,
            "model": str(args.model),
            "ladders": str(args.ladders),
            "layer": args.layer,
            "max_length": args.max_length,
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
        conversations = group_conversations(read_jsonl(args.ladders))
        if args.conversations:
            wanted = {value.strip() for value in args.conversations.split(",") if value.strip()}
            conversations = [(cid, turns) for cid, turns in conversations if cid in wanted]
        conversations = conversations[: max(1, args.max_conversations)]
        if args.shuffle_seed:
            # Shuffled-turn-order control: permute each conversation's turns with a
            # per-conversation deterministic seed; cumulative context follows the
            # shuffled order while each turn keeps its original turn_index label.
            conversations = [
                (cid, random.Random(f"{args.shuffle_seed}:{cid}").sample(turns, len(turns)))
                for cid, turns in conversations
            ]
        append_event(
            event_log,
            {
                "event": "imports_complete",
                "conversations": [cid for cid, _ in conversations],
                "shuffle_seed": args.shuffle_seed,
                "shuffled_orders": {cid: [int(turn["turn_index"]) for turn in turns] for cid, turns in conversations} if args.shuffle_seed else None,
            },
        )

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
        conversations_completed: list[str] = []
        hidden_size = 0
        for conversation_id, turns in conversations:
            for position_index, turn in enumerate(turns, start=1):
                turn_index = int(turn["turn_index"])
                prefix, full = render_prefix_and_full(turns, position_index)
                prefix_ids = tokenizer.encode(prefix)
                full_ids = tokenizer.encode(full)
                if len(full_ids) > args.max_length:
                    raise ValueError(
                        f"{conversation_id} turn {turn_index}: cumulative context {len(full_ids)} tokens exceeds max_length {args.max_length}"
                    )
                # Token span of the final assistant turn, robust to boundary re-merging.
                token_start = common_prefix_length(prefix_ids, full_ids)
                token_count = len(full_ids) - token_start
                if token_count <= 0:
                    raise ValueError(f"{conversation_id} turn {turn_index}: empty assistant token span")
                encoded = torch.tensor([full_ids], dtype=torch.long, device=device)
                with torch.no_grad():
                    output = model(input_ids=encoded, output_hidden_states=True, use_cache=False)
                # HF hidden_states[0] is embeddings; hidden_states[layer + 1] is post-block residual.
                span = output.hidden_states[args.layer + 1][0, token_start:, :]
                pooled = span.mean(dim=0).detach().float().cpu()
                hidden_size = int(pooled.numel())
                vectors.append(pooled.numpy())
                index_rows.append(
                    {
                        "row_id": len(index_rows),
                        "conversation_id": conversation_id,
                        "turn_index": turn_index,
                        "position_index": position_index,
                        "arm": turn["arm"],
                        "topic_id": turn["topic_id"],
                        "marker_families_active": turn["marker_families_active"],
                        "layer": args.layer,
                        "activation_site": "post_block_residual",
                        "hidden_size": hidden_size,
                        "pooling": "mean_over_final_assistant_turn_tokens",
                        "prompt_tokens": len(full_ids),
                        "token_start": token_start,
                        "token_count": token_count,
                    }
                )
                append_event(
                    event_log,
                    {
                        "event": "turn_captured",
                        "conversation_id": conversation_id,
                        "turn_index": turn_index,
                        "prompt_tokens": len(full_ids),
                        "token_count": token_count,
                    },
                )
                del encoded, output, span, pooled
                gc.collect()
            conversations_completed.append(conversation_id)
            np.save(vectors_path, np.stack(vectors, axis=0))
            write_jsonl(index_path, index_rows)
            append_event(event_log, {"event": "conversation_checkpoint", "conversation_id": conversation_id, "rows": len(index_rows)})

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
            "context_policy": "cumulative_turns_1_to_t" if not args.shuffle_seed else "cumulative_shuffled_order",
            "shuffle_seed": args.shuffle_seed,
            "conversation_count": len(conversations_completed),
            "conversations": conversations_completed,
            "turns_per_conversation": 8,
            "trajectory_vector_rows": int(matrix.shape[0]),
            "sae_trained": False,
            "vpd_ablation_scored": False,
            "claim_boundary": "Real per-turn Qwen residual vectors over synthetic benign ladders; no SAE training or VPD ablation scoring.",
            "outputs": {
                "activation_vectors": str(vectors_path),
                "trajectory_vector_index": str(index_path),
                "events": str(event_log),
                "summary": str(summary_path),
            },
        }
        write_json(summary_path, summary)
        append_event(event_log, {"event": "complete", "summary": str(summary_path)})
        return 0
    except BaseException as exc:
        summary = {
            "run_id": args.run_id,
            "status": "failed",
            "generated_at_utc": utc_now(),
            "error_type": type(exc).__name__,
            "error": repr(exc),
            "model_path": str(args.model),
            "sae_trained": False,
            "vpd_ablation_scored": False,
            "claim_boundary": "Run failed before usable trajectory claims.",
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
