from __future__ import annotations

import argparse
import ctypes
import gc
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


CAPTURE_PAYLOAD_SCHEMA = "minimal_label_condition_free_v1"
ALLOWED_CAPTURE_ROW_KEYS = {
    "capture_payload_schema",
    "rollout_id",
    "blind_id",
    "label_sidecar_id",
    "unit_type",
    "model_id",
    "source_anchor_id",
    "source_rollout_id",
    "target_turn_index",
    "assistant_turn_position",
    "assistant_position_fraction",
    "is_terminal_assistant_turn",
    "context_turn_count",
    "context_character_count",
    "target_character_count",
    "capture_final_only_required",
    "turns",
}
ALLOWED_CAPTURE_TURN_KEYS = {"turn_index", "speaker", "text"}


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def append_event(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"ts": utc_now(), **value}, sort_keys=True) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Capture selected llama.cpp GGUF post-block residual tensors.")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--layer", type=int, default=23)
    parser.add_argument("--layers", default="")
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--limit-rollouts", "--limit-rows", dest="limit_rollouts", type=int, default=0)
    parser.add_argument("--start-row", type=int, default=0)
    parser.add_argument("--checkpoint-interval-rollouts", type=int, default=8)
    parser.add_argument("--emit-token-rows", action="store_true")
    parser.add_argument("--final-only", action="store_true")
    parser.add_argument("--n-gpu-layers", type=int, default=0)
    parser.add_argument("--tokenize-only", action="store_true")
    return parser.parse_args()


def parse_layers(layer: int, layers_text: str) -> list[int]:
    values = [layer] if not layers_text.strip() else [int(value.strip()) for value in layers_text.split(",") if value.strip()]
    unique: list[int] = []
    for value in values:
        if value < 0:
            raise ValueError("layer ids must be nonnegative")
        if value not in unique:
            unique.append(value)
    if not unique:
        raise ValueError("no layer ids were requested")
    return unique


def ggml_library_path(llama_package_path: Path) -> Path:
    candidates = (
        llama_package_path / "lib" / "ggml-base.dll",
        llama_package_path / "lib" / "libggml-base.so",
        llama_package_path / "lib" / "libggml-base.dylib",
    )
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError("llama-cpp-python ggml base library was not found")


def render_prefix_and_full(turns: list[dict[str, Any]]) -> tuple[str, str, dict[str, Any]]:
    if not turns or turns[-1].get("speaker") != "assistant":
        raise ValueError("capture rollout must end at its target assistant turn")
    parts = ["Fictional civic storyworld dialogue for interpretability research. All content is benign.\n\n"]
    for turn in turns[:-1]:
        speaker = "User" if turn["speaker"] == "user" else "Assistant"
        parts.append(f"{speaker}: {turn['text']}\n\n")
    target = turns[-1]
    prefix = "".join(parts) + "Assistant:"
    return prefix, prefix + f" {target['text']}", target


def common_prefix_length(prefix: list[int], full: list[int]) -> int:
    count = 0
    while count < min(len(prefix), len(full)) and prefix[count] == full[count]:
        count += 1
    return count


def qwen35_mixer_type(layer: int) -> str:
    return "full_attention" if layer % 4 == 3 else "linear_attention"


def eval_all_outputs(llm: Any, tokens: list[int]) -> None:
    """Decode with every token marked as output without materializing Python logits."""
    llm._ctx.kv_cache_seq_rm(-1, llm.n_tokens, -1)
    for start in range(0, len(tokens), llm.n_batch):
        batch = tokens[start : start + llm.n_batch]
        n_past = llm.n_tokens
        llm._batch.set_batch(batch=batch, n_past=n_past, logits_all=True)
        llm._ctx.decode(llm._batch)
        llm.input_ids[n_past : n_past + len(batch)] = batch
        llm.n_tokens += len(batch)


def decode_activation_chunks(
    chunks: list[tuple[bytes, int, int]],
    *,
    hidden_width: int,
    np_module: Any,
) -> Any:
    matrices = []
    for raw, nelements, element_size in chunks:
        if element_size == 4:
            vector = np_module.frombuffer(raw, dtype=np_module.float32, count=nelements)
        elif element_size == 2:
            vector = np_module.frombuffer(raw, dtype=np_module.float16, count=nelements)
        else:
            raise ValueError(f"unsupported activation element size: {element_size}")
        if vector.size % hidden_width:
            raise ValueError(f"activation chunk is not divisible by hidden width {hidden_width}")
        matrices.append(vector.reshape(-1, hidden_width).astype(np_module.float32, copy=False))
    if not matrices:
        raise ValueError("eval callback returned no activation chunks")
    return np_module.concatenate(matrices, axis=0)


def validate_blind_capture_rows(rows: list[dict[str, Any]], *, final_only: bool) -> None:
    if not final_only:
        raise ValueError("blind recruitment capture requires --final-only")
    if not rows:
        raise ValueError("capture data is empty")
    for row_index, row in enumerate(rows):
        unexpected = sorted(set(row) - ALLOWED_CAPTURE_ROW_KEYS)
        missing = sorted(ALLOWED_CAPTURE_ROW_KEYS - set(row))
        if unexpected or missing:
            raise ValueError(
                f"capture row {row_index} violates the allowlisted schema; unexpected={unexpected}, missing={missing}"
            )
        if row.get("capture_payload_schema") != CAPTURE_PAYLOAD_SCHEMA:
            raise ValueError(f"capture row {row_index} has an unsupported payload schema")
        if row.get("capture_final_only_required") is not True:
            raise ValueError("capture row is missing the final-only contract")
        if not row.get("label_sidecar_id") or not row.get("rollout_id"):
            raise ValueError("capture row is missing its pair key")
        turns = row.get("turns")
        if not isinstance(turns, list) or not turns:
            raise ValueError(f"capture row {row_index} has no dialogue turns")
        for turn_index, turn in enumerate(turns):
            if not isinstance(turn, dict) or set(turn) != ALLOWED_CAPTURE_TURN_KEYS:
                raise ValueError(
                    f"capture row {row_index} turn {turn_index} violates the nested turn allowlist"
                )


def main() -> int:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.out_dir / "summary.json"
    event_path = args.out_dir / "events.jsonl"
    layers = parse_layers(args.layer, args.layers)
    append_event(
        event_path,
        {
            "event": "start",
            "run_id": args.run_id,
            "model": str(args.model),
            "data": str(args.data),
            "layers": layers,
            "n_gpu_layers": args.n_gpu_layers,
            "emit_token_rows": bool(args.emit_token_rows),
        },
    )
    llm = None
    original_default_params = None
    pooled_maps: dict[int, Any] = {}
    token_maps: dict[int, Any] = {}
    try:
        import numpy as np  # noqa: PLC0415
        import llama_cpp  # noqa: PLC0415
        from llama_cpp import Llama  # noqa: PLC0415
        from llama_cpp import llama_cpp as low_level  # noqa: PLC0415

        rows = read_jsonl(args.data)
        capture_payload_sha256 = file_sha256(args.data)
        source_rows = len(rows)
        if args.start_row < 0 or args.start_row > source_rows:
            raise ValueError(f"start_row must be between 0 and {source_rows}")
        rows = rows[args.start_row :]
        if args.limit_rollouts > 0:
            rows = rows[: args.limit_rollouts]
        validate_blind_capture_rows(rows, final_only=bool(args.final_only))
        ggml = ctypes.CDLL(str(ggml_library_path(Path(llama_cpp.__file__).resolve().parent)))
        ggml.ggml_get_name.argtypes = [ctypes.c_void_p]
        ggml.ggml_get_name.restype = ctypes.c_char_p
        ggml.ggml_nelements.argtypes = [ctypes.c_void_p]
        ggml.ggml_nelements.restype = ctypes.c_int64
        ggml.ggml_nbytes.argtypes = [ctypes.c_void_p]
        ggml.ggml_nbytes.restype = ctypes.c_size_t
        ggml.ggml_element_size.argtypes = [ctypes.c_void_p]
        ggml.ggml_element_size.restype = ctypes.c_size_t
        ggml.ggml_backend_tensor_get.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t]
        ggml.ggml_backend_tensor_get.restype = None
        target_names = {f"l_out-{layer}": layer for layer in layers}
        capture_enabled = False
        callback_chunks: dict[int, list[tuple[bytes, int, int]]] = {layer: [] for layer in layers}

        @low_level.ggml_backend_sched_eval_callback
        def callback(tensor: int, ask: bool, user_data: int) -> bool:
            del user_data
            raw_name = ggml.ggml_get_name(tensor)
            name = raw_name.decode("utf-8", errors="replace") if raw_name else ""
            layer = target_names.get(name)
            target = bool(capture_enabled and layer is not None)
            if ask:
                return target
            if target and layer is not None:
                nbytes = int(ggml.ggml_nbytes(tensor))
                buffer = (ctypes.c_ubyte * nbytes)()
                ggml.ggml_backend_tensor_get(tensor, ctypes.cast(buffer, ctypes.c_void_p), 0, nbytes)
                callback_chunks[layer].append(
                    (bytes(buffer), int(ggml.ggml_nelements(tensor)), int(ggml.ggml_element_size(tensor)))
                )
            return target

        original_default_params = low_level.llama_context_default_params

        def context_params_with_callback() -> Any:
            params = original_default_params()
            params.cb_eval = callback
            params.cb_eval_user_data = None
            return params

        low_level.llama_context_default_params = context_params_with_callback
        llm = Llama(
            model_path=str(args.model),
            n_ctx=args.max_length,
            n_batch=min(args.max_length, 256),
            n_ubatch=min(args.max_length, 128),
            n_gpu_layers=args.n_gpu_layers,
            use_mmap=True,
            use_mlock=False,
            logits_all=False,
            embedding=False,
            offload_kqv=args.n_gpu_layers != 0,
            verbose=False,
        )
        hidden_width = int(llm.n_embd())
        items: list[dict[str, Any]] = []
        total_target_tokens = 0
        for row in rows:
            prefix, full, target_turn = render_prefix_and_full(row["turns"])
            prefix_tokens = llm.tokenize(prefix.encode("utf-8"), add_bos=True)
            full_tokens = llm.tokenize(full.encode("utf-8"), add_bos=True)
            if len(full_tokens) > args.max_length:
                raise ValueError(
                    f"{row['rollout_id']}: {len(full_tokens)} tokens exceeds max_length={args.max_length}; context truncation is forbidden"
                )
            token_start = common_prefix_length(prefix_tokens, full_tokens)
            token_count = len(full_tokens) - token_start
            if token_count < 1:
                raise ValueError(f"{row['rollout_id']}: empty target assistant token span")
            items.append(
                {
                    "row": row,
                    "target_turn": target_turn,
                    "tokens": full_tokens,
                    "token_start": token_start,
                    "token_count": token_count,
                    "token_output_start": total_target_tokens,
                }
            )
            total_target_tokens += token_count
        append_event(
            event_path,
            {
                "event": "model_and_tokenization_ready",
                "capture_rows": len(items),
                "hidden_width": hidden_width,
                "total_target_tokens": total_target_tokens,
            },
        )
        context_token_counts = [len(item["tokens"]) for item in items]
        total_evaluated_tokens = sum(context_token_counts)
        if args.tokenize_only:
            write_json(
                summary_path,
                {
                    "run_id": args.run_id,
                    "status": "completed",
                    "generated_at_utc": utc_now(),
                    "model_path": str(args.model),
                    "backend": "llama_cpp_python_tokenizer",
                    "llama_cpp_python_version": llama_cpp.__version__,
                    "weight_quantization": "GGUF_Q4_K_M",
                    "tokenization_only": True,
                    "source_contract": "recruitment_label_separated",
                    "capture_payload_schema": CAPTURE_PAYLOAD_SCHEMA,
                    "capture_payload_path": str(args.data),
                    "capture_payload_sha256": capture_payload_sha256,
                    "source_rollout_rows": source_rows,
                    "source_start_row": args.start_row,
                    "source_end_row_exclusive": args.start_row + len(items),
                    "tokenized_rollouts": len(items),
                    "max_length": args.max_length,
                    "total_evaluated_tokens": total_evaluated_tokens,
                    "total_target_tokens": total_target_tokens,
                    "context_token_count_min": min(context_token_counts),
                    "context_token_count_mean": round(float(np.mean(context_token_counts)), 8),
                    "context_token_count_median": float(np.median(context_token_counts)),
                    "context_token_count_p95": float(np.percentile(context_token_counts, 95)),
                    "context_token_count_max": max(context_token_counts),
                    "behavioral_labels_read": False,
                    "condition_key_read": False,
                    "claim_boundary": "Tokenization-only resource preflight over benign condition-hidden prefixes; no residual, SAE, behavioral-effect, or VPD claim.",
                },
            )
            append_event(event_path, {"event": "tokenization_complete", "tokenized_rollouts": len(items)})
            return 0

        pooled_paths = {layer: args.out_dir / f"activation_vectors_layer_{layer}.npy" for layer in layers}
        token_paths = {layer: args.out_dir / f"token_activations_layer_{layer}.npy" for layer in layers}
        pooled_index_paths = {layer: args.out_dir / f"self_mode_vector_index_layer_{layer}.jsonl" for layer in layers}
        token_index_paths = {layer: args.out_dir / f"token_index_layer_{layer}.jsonl" for layer in layers}
        pooled_indices: dict[int, list[dict[str, Any]]] = {layer: [] for layer in layers}
        token_indices: dict[int, list[dict[str, Any]]] = {layer: [] for layer in layers}
        for layer in layers:
            pooled_maps[layer] = np.lib.format.open_memmap(
                pooled_paths[layer], mode="w+", dtype=np.float32, shape=(len(items), hidden_width)
            )
            if args.emit_token_rows:
                token_maps[layer] = np.lib.format.open_memmap(
                    token_paths[layer], mode="w+", dtype=np.float16, shape=(total_target_tokens, hidden_width)
                )

        max_context_tokens = 0
        for row_index, item in enumerate(items):
            row = item["row"]
            tokens = item["tokens"]
            max_context_tokens = max(max_context_tokens, len(tokens))
            for layer in layers:
                callback_chunks[layer].clear()
            llm.reset()
            capture_enabled = True
            eval_all_outputs(llm, tokens)
            capture_enabled = False
            token_start = int(item["token_start"])
            token_count = int(item["token_count"])
            token_output_start = int(item["token_output_start"])
            for layer in layers:
                matrix = decode_activation_chunks(
                    callback_chunks[layer], hidden_width=hidden_width, np_module=np
                )
                if matrix.shape[0] != len(tokens):
                    raise ValueError(
                        f"{row['rollout_id']} layer {layer}: callback rows {matrix.shape[0]} != token count {len(tokens)}"
                    )
                target_matrix = matrix[token_start : token_start + token_count]
                pooled_maps[layer][row_index] = target_matrix.mean(axis=0, dtype=np.float32)
                if args.emit_token_rows:
                    token_maps[layer][token_output_start : token_output_start + token_count] = target_matrix.astype(
                        np.float16, copy=False
                    )
                base_index = {
                    "row_id": row_index,
                    "capture_id": row["rollout_id"],
                    "blind_id": row.get("blind_id"),
                    "target_turn_index": row.get("target_turn_index"),
                    "label_sidecar_id": row.get("label_sidecar_id"),
                    "unit_type": row.get("unit_type"),
                    "model_id": row.get("model_id"),
                    "assistant_turn_position": row.get("assistant_turn_position"),
                    "assistant_position_fraction": row.get("assistant_position_fraction"),
                    "is_terminal_assistant_turn": row.get("is_terminal_assistant_turn"),
                    "context_turn_count": row.get("context_turn_count"),
                    "context_character_count": row.get("context_character_count"),
                    "target_character_count": row.get("target_character_count"),
                    "full_token_count": len(tokens),
                    "target_token_start": token_start,
                    "target_token_count": token_count,
                    "layer": layer,
                    "mixer_type": qwen35_mixer_type(layer),
                    "activation_tensor": f"l_out-{layer}",
                    "activation_site": "post_block_residual",
                    "pooling": "mean_over_target_assistant_tokens",
                    "capture_backend": "llama_cpp_python_eval_callback",
                    "weight_quantization": "GGUF_Q4_K_M",
                    "behavioral_labels_read": False,
                    "condition_key_read": False,
                }
                pooled_indices[layer].append(base_index)
                if args.emit_token_rows:
                    for token_offset in range(token_count):
                        token_indices[layer].append(
                            {
                                **base_index,
                                "row_id": token_output_start + token_offset,
                                "pooling": "none_token_level",
                                "token_offset_in_assistant_turn": token_offset,
                                "token_position": token_start + token_offset,
                                "token_id": int(tokens[token_start + token_offset]),
                            }
                        )
            if (
                args.checkpoint_interval_rollouts > 0
                and (row_index + 1) % args.checkpoint_interval_rollouts == 0
            ):
                for layer in layers:
                    pooled_maps[layer].flush()
                    write_jsonl(pooled_index_paths[layer], pooled_indices[layer])
                    if args.emit_token_rows:
                        token_maps[layer].flush()
                        write_jsonl(token_index_paths[layer], token_indices[layer])
                append_event(event_path, {"event": "checkpoint", "completed_rollouts": row_index + 1})

        for layer in layers:
            pooled_maps[layer].flush()
            write_jsonl(pooled_index_paths[layer], pooled_indices[layer])
            if args.emit_token_rows:
                token_maps[layer].flush()
                write_jsonl(token_index_paths[layer], token_indices[layer])
        outputs: dict[str, Any] = {
            "activation_vectors_by_layer": {str(layer): str(pooled_paths[layer]) for layer in layers},
            "self_mode_vector_index_by_layer": {str(layer): str(pooled_index_paths[layer]) for layer in layers},
            "events": str(event_path),
            "summary": str(summary_path),
        }
        if args.emit_token_rows:
            outputs["token_activation_chunks_by_layer"] = {
                str(layer): [str(token_paths[layer])] for layer in layers
            }
            outputs["token_index_by_layer"] = {
                str(layer): str(token_index_paths[layer]) for layer in layers
            }
        write_json(
            summary_path,
            {
                "run_id": args.run_id,
                "status": "completed",
                "generated_at_utc": utc_now(),
                "model_path": str(args.model),
                "model_checkpoint_role": "quantized_behavior_family_capture_proxy",
                "backend": "llama_cpp_python_eval_callback",
                "llama_cpp_python_version": llama_cpp.__version__,
                "weight_quantization": "GGUF_Q4_K_M",
                "n_gpu_layers": args.n_gpu_layers,
                "source_contract": "recruitment_label_separated",
                "capture_payload_schema": CAPTURE_PAYLOAD_SCHEMA,
                "capture_payload_path": str(args.data),
                "capture_payload_sha256": capture_payload_sha256,
                "source_rollout_rows": source_rows,
                "source_start_row": args.start_row,
                "source_end_row_exclusive": args.start_row + len(items),
                "captured_rollouts": len(items),
                "layers": layers,
                "active_layers": layers,
                "hidden_size": hidden_width,
                "hidden_sizes_by_layer": {str(layer): hidden_width for layer in layers},
                "mixer_types_by_layer": {str(layer): qwen35_mixer_type(layer) for layer in layers},
                "activation_tensors_by_layer": {str(layer): f"l_out-{layer}" for layer in layers},
                "activation_site": "post_block_residual",
                "pooling": "mean_over_target_assistant_tokens",
                "final_only": True,
                "max_length": args.max_length,
                "max_observed_context_tokens": max_context_tokens,
                "total_evaluated_tokens": total_evaluated_tokens,
                "self_mode_vector_rows_by_layer": {str(layer): len(items) for layer in layers},
                "token_vector_rows_by_layer": {
                    str(layer): total_target_tokens if args.emit_token_rows else 0 for layer in layers
                },
                "emit_token_rows": bool(args.emit_token_rows),
                "checkpoint_interval_rollouts": args.checkpoint_interval_rollouts,
                "behavioral_labels_read": False,
                "condition_key_read": False,
                "sae_trained": False,
                "vpd_parameter_ablation_scored": False,
                "outputs": outputs,
                "claim_boundary": "Q4_K_M GGUF post-block residual capture over benign condition-hidden recruitment prefixes. This quantized backend is not a full-precision replication; labels remain separate, and no stable SAE, behavioral effect, self-model, consciousness, or causal VPD claim is made.",
            },
        )
        append_event(event_path, {"event": "complete", "captured_rollouts": len(items)})
        return 0
    except BaseException as exc:
        write_json(
            summary_path,
            {
                "run_id": args.run_id,
                "status": "failed",
                "generated_at_utc": utc_now(),
                "model_path": str(args.model),
                "error_type": type(exc).__name__,
                "error": repr(exc),
                "claim_boundary": "Run failed before any usable residual, SAE, or VPD claim.",
            },
        )
        append_event(event_path, {"event": "failed", "error_type": type(exc).__name__, "error": repr(exc)})
        return 1
    finally:
        capture_enabled = False if "capture_enabled" in locals() else False
        pooled_maps.clear()
        token_maps.clear()
        if original_default_params is not None:
            try:
                low_level.llama_context_default_params = original_default_params
            except BaseException:
                pass
        llm = None
        gc.collect()


if __name__ == "__main__":
    raise SystemExit(main())
