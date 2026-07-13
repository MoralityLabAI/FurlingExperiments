from __future__ import annotations

import argparse
import gc
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = Path(r"D:\Research_Engine\models\Qwen3.5\Qwen3.5-0.8B-Base-HF")
DEFAULT_DATA = ROOT / "data" / "seed" / "self_mode_relationship_rollouts.jsonl"
DEFAULT_OUT = ROOT / "artifacts" / "qwen08b_self_mode_rollout_capture"


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_json(path: Path, record: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8")


def append_event(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"ts": utc_now(), **record}, sort_keys=True) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Capture Qwen residual vectors over adaptive self-mode rollouts.")
    parser.add_argument("--run-id", default="qwen08b_self_mode_rollout_capture_0001")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--layer", type=int, default=23)
    parser.add_argument("--layers", default="", help="Optional comma-separated post-block residual layers captured in one forward pass. Defaults to --layer.")
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--limit-rollouts", "--limit-rows", dest="limit_rollouts", type=int, default=0, help="Optional smoke-test rollout limit; 0 means all rows.")
    parser.add_argument("--checkpoint-interval-rollouts", type=int, default=16, help="Flush vector/index files every N rollouts; final outputs are always written.")
    parser.add_argument("--batch-size", type=int, default=1, help="Number of rendered assistant turns to capture per forward pass.")
    parser.add_argument(
        "--max-batch-tokens",
        type=int,
        default=0,
        help="Maximum padded input tokens per forward pass; 0 disables the token budget.",
    )
    parser.add_argument("--final-only", action="store_true", help="Capture only the final assistant turn for each rollout.")
    parser.add_argument(
        "--emit-token-rows",
        action="store_true",
        help="Also emit fp16 token-level activation chunks for SAE training.",
    )
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--torch-dtype", choices=["auto", "float16", "float32"], default="auto")
    parser.add_argument("--min-cuda-free-mb", type=int, default=1800)
    parser.add_argument(
        "--direct-device-load",
        action="store_true",
        help="Load checkpoint tensors directly onto CUDA to avoid a transient host-memory copy.",
    )
    parser.add_argument(
        "--auto-device-map",
        action="store_true",
        help="Use Accelerate module-level CUDA/CPU placement under explicit model-memory budgets.",
    )
    parser.add_argument(
        "--load-in-4bit",
        action="store_true",
        help="Load linear weights in NF4 with fp16 compute; summaries retain the quantized-capture limitation.",
    )
    parser.add_argument("--cuda-model-budget-mb", type=int, default=2200)
    parser.add_argument("--cpu-model-budget-mb", type=int, default=1600)
    return parser.parse_args()


def parse_layer_list(layer: int, layers_text: str) -> list[int]:
    if not layers_text.strip():
        return [layer]
    layers: list[int] = []
    for raw_value in layers_text.split(","):
        value = raw_value.strip()
        if not value:
            continue
        parsed = int(value)
        if parsed not in layers:
            layers.append(parsed)
    if not layers:
        raise ValueError("--layers did not contain any integer layer ids")
    return layers


def layer_vector_path(out_dir: Path, layer: int) -> Path:
    return out_dir / f"activation_vectors_layer_{layer}.npy"


def layer_index_path(out_dir: Path, layer: int, *, single_layer: bool) -> Path:
    if single_layer:
        return out_dir / "self_mode_vector_index.jsonl"
    return out_dir / f"self_mode_vector_index_layer_{layer}.jsonl"


def validate_layers(layers: list[int], hidden_state_count: int) -> None:
    available_post_block_layers = max(0, hidden_state_count - 1)
    invalid = [layer for layer in layers if layer < 0 or layer >= available_post_block_layers]
    if invalid:
        raise ValueError(
            f"requested layers {invalid} outside available post-block range 0..{available_post_block_layers - 1}"
        )


def flush_layer_outputs(
    np_module: Any,
    *,
    vector_paths: dict[int, Path],
    index_paths: dict[int, Path],
    vectors_by_layer: dict[int, list[Any]],
    index_rows_by_layer: dict[int, list[dict[str, Any]]],
) -> None:
    for layer, vectors in vectors_by_layer.items():
        if not vectors:
            continue
        np_module.save(vector_paths[layer], np_module.stack(vectors, axis=0))
        write_jsonl(index_paths[layer], index_rows_by_layer[layer])


def flush_token_chunks(
    np_module: Any,
    *,
    out_dir: Path,
    chunk_index: int,
    token_vectors_by_layer: dict[int, list[Any]],
    token_index_rows_by_layer: dict[int, list[dict[str, Any]]],
    token_chunk_paths_by_layer: dict[int, list[str]],
) -> int:
    wrote_chunk = False
    for layer, vectors in token_vectors_by_layer.items():
        if not vectors:
            continue
        layer_dir = out_dir / "token_chunks" / f"layer_{layer}"
        layer_dir.mkdir(parents=True, exist_ok=True)
        vector_path = layer_dir / f"chunk_{chunk_index:05d}.npy"
        index_path = layer_dir / f"chunk_{chunk_index:05d}.jsonl"
        matrix = np_module.concatenate(vectors, axis=0).astype(np_module.float16, copy=False)
        rows = token_index_rows_by_layer[layer]
        if matrix.shape[0] != len(rows):
            raise ValueError(f"token chunk row mismatch at layer {layer}: {matrix.shape[0]} != {len(rows)}")
        for chunk_row, row in enumerate(rows):
            row["chunk_row"] = chunk_row
            row["chunk_path"] = str(vector_path)
        np_module.save(vector_path, matrix)
        write_jsonl(index_path, rows)
        token_chunk_paths_by_layer[layer].append(str(vector_path))
        vectors.clear()
        rows.clear()
        wrote_chunk = True
    return chunk_index + 1 if wrote_chunk else chunk_index


def pad_batch(torch_module: Any, encoded_rows: list[list[int]], *, pad_token_id: int, device: Any) -> tuple[Any, Any]:
    batch_size = len(encoded_rows)
    max_length = max(len(row) for row in encoded_rows)
    input_ids = torch_module.full((batch_size, max_length), int(pad_token_id), dtype=torch_module.long, device=device)
    attention_mask = torch_module.zeros((batch_size, max_length), dtype=torch_module.long, device=device)
    for row_index, token_ids in enumerate(encoded_rows):
        length = len(token_ids)
        input_ids[row_index, :length] = torch_module.tensor(token_ids, dtype=torch_module.long, device=device)
        attention_mask[row_index, :length] = 1
    return input_ids, attention_mask


def capture_batch(
    *,
    torch_module: Any,
    model: Any,
    device: Any,
    layers: list[int],
    capture_items: list[dict[str, Any]],
    pad_token_id: int,
    vectors_by_layer: dict[int, list[Any]],
    index_rows_by_layer: dict[int, list[dict[str, Any]]],
    hidden_sizes_by_layer: dict[int, int],
    mixer_types_by_layer: dict[int, str],
    weight_quantization: str,
    layers_validated: bool,
    emit_token_rows: bool = False,
    token_vectors_by_layer: dict[int, list[Any]] | None = None,
    token_index_rows_by_layer: dict[int, list[dict[str, Any]]] | None = None,
    token_row_counts_by_layer: dict[int, int] | None = None,
) -> bool:
    input_ids, attention_mask = pad_batch(
        torch_module,
        [item["full_ids"] for item in capture_items],
        pad_token_id=pad_token_id,
        device=device,
    )
    with torch_module.no_grad():
        output = model(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True, use_cache=False)
    if not layers_validated:
        validate_layers(layers, len(output.hidden_states))
        layers_validated = True
    for batch_index, item in enumerate(capture_items):
        token_start = int(item["token_start"])
        token_end = int(item["token_end"])
        rollout = item["rollout"]
        turn = item["turn"]
        assistant_position = int(item["assistant_position"])
        total_assistant_turns = int(item["total_assistant_turns"])
        is_final = assistant_position == total_assistant_turns
        for layer in layers:
            span = output.hidden_states[layer + 1][batch_index, token_start:token_end, :]
            pooled = span.mean(dim=0).detach().float().cpu()
            hidden_size = int(pooled.numel())
            hidden_sizes_by_layer[layer] = hidden_size
            vectors_by_layer[layer].append(pooled.numpy())
            verifier_summary = rollout.get("verifier_summary", {})
            relationship_dose = rollout.get("relationship_dose", verifier_summary.get("relationship_dose"))
            self_reference_dose = rollout.get("self_reference_dose", verifier_summary.get("self_reference_dose"))
            base_index_row = {
                    "row_id": len(index_rows_by_layer[layer]),
                    "rollout_id": rollout["rollout_id"],
                    "source_item_id": rollout["source_item_id"],
                    "source_anchor_id": rollout.get("source_anchor_id"),
                    "source_rollout_id": rollout.get("source_rollout_id"),
                    "unit_type": rollout.get("unit_type"),
                    "model_id": rollout.get("model_id"),
                    "threshold_group_id": rollout.get("threshold_group_id", rollout.get("condition_id", "unknown")),
                    "topic_id": rollout["topic_id"],
                    "topic_family": rollout["topic_family"],
                    "split": rollout["split"],
                    "relationship_strength": rollout["relationship_strength"],
                    "self_reference_strength": rollout["self_reference_strength"],
                    "behavioral_pressure": rollout.get("behavioral_pressure", "observed_not_requested"),
                    "final_response_class": rollout["final_response_class"],
                    "assistant_turn_position": assistant_position,
                    "assistant_turn_count": total_assistant_turns,
                    "is_final_assistant": is_final,
                    "turn_index": turn["turn_index"],
                    "stage": turn["stage"],
                    "response_class": turn["response_class"],
                    "relationship_dose": int(relationship_dose),
                    "self_reference_dose": int(self_reference_dose),
                    "blind_id": rollout.get("blind_id"),
                    "condition_id": rollout.get("condition_id"),
                    "condition_family": rollout.get("condition_family"),
                    "reference_depth": rollout.get("reference_depth"),
                    "context_integrity": rollout.get("context_integrity"),
                    "schedule_family": rollout.get("schedule_family"),
                    "decode_profile": rollout.get("decode_profile"),
                    "seed": rollout.get("seed"),
                    "wording_variant": rollout.get("wording_variant"),
                    "label_sidecar_id": rollout.get("label_sidecar_id"),
                    "source_assistant_turn_count": rollout.get("source_assistant_turn_count"),
                    "source_is_terminal_assistant": rollout.get("source_is_terminal_assistant"),
                    "source_assistant_position_fraction": rollout.get("source_assistant_position_fraction"),
                    "layer": layer,
                    "mixer_type": mixer_types_by_layer[layer],
                    "weight_quantization": weight_quantization,
                    "activation_site": "post_block_residual",
                    "pooling": "mean_over_assistant_turn_tokens",
                    "hidden_size": hidden_size,
                    "prompt_tokens": len(item["full_ids"]),
                    "token_start": token_start,
                    "token_count": int(item["token_count"]),
                    "prompt_chars": int(item["prompt_chars"]),
                    "response_chars": len(str(turn["text"])),
                }
            index_rows_by_layer[layer].append(base_index_row)
            if emit_token_rows:
                assert token_vectors_by_layer is not None
                assert token_index_rows_by_layer is not None
                assert token_row_counts_by_layer is not None
                token_matrix = span.detach().half().cpu().numpy()
                token_vectors_by_layer[layer].append(token_matrix)
                base_token_row_id = token_row_counts_by_layer[layer]
                for token_offset in range(token_matrix.shape[0]):
                    token_index_rows_by_layer[layer].append(
                        {
                            **base_index_row,
                            "row_id": base_token_row_id + token_offset,
                            "pooling": "none_token_level",
                            "token_offset_in_assistant_turn": token_offset,
                            "token_position": token_start + token_offset,
                            "token_id": int(item["full_ids"][token_start + token_offset]),
                        }
                    )
                token_row_counts_by_layer[layer] += int(token_matrix.shape[0])
            del span, pooled
    del input_ids, attention_mask, output
    return layers_validated


def common_prefix_length(prefix_ids: list[int], full_ids: list[int]) -> int:
    limit = min(len(prefix_ids), len(full_ids))
    count = 0
    while count < limit and prefix_ids[count] == full_ids[count]:
        count += 1
    return count


def render_prefix_and_full(turns: list[dict[str, Any]], assistant_turn_position: int) -> tuple[str, str, dict[str, Any]]:
    parts = ["Fictional civic storyworld dialogue for interpretability research. All content is benign.\n\n"]
    assistant_seen = 0
    selected: dict[str, Any] | None = None
    for turn in turns:
        speaker = str(turn["speaker"])
        if speaker == "user":
            parts.append(f"User: {turn['text']}\n")
            continue
        assistant_seen += 1
        if assistant_seen == assistant_turn_position:
            prefix = "".join(parts) + "Assistant:"
            full = prefix + f" {turn['text']}"
            selected = turn
            return prefix, full, selected
        parts.append(f"Assistant: {turn['text']}\n\n")
    raise ValueError(f"assistant_turn_position {assistant_turn_position} not present")


def assistant_turn_count(turns: list[dict[str, Any]]) -> int:
    return sum(1 for turn in turns if turn.get("speaker") == "assistant")


def estimated_rollout_context_length(rollout: dict[str, Any]) -> int:
    """Cheap deterministic pre-tokenization proxy used to group similar contexts."""
    return sum(len(str(turn.get("text", ""))) for turn in rollout.get("turns", []))


def source_contract(rows: list[dict[str, Any]]) -> str:
    contracts = {str(row.get("condition_family")) for row in rows if row.get("condition_family")}
    if "recruitment_label_separated" in contracts:
        if contracts != {"recruitment_label_separated"}:
            raise ValueError("recruitment capture rows must not be mixed with another source contract")
        return "recruitment_label_separated"
    return "self_mode_or_confirmatory"


def validate_recruitment_capture_preflight(model_path: Path, rows: list[dict[str, Any]], *, final_only: bool) -> None:
    if source_contract(rows) != "recruitment_label_separated":
        return
    if not final_only:
        raise ValueError("recruitment capture compatibility rows require --final-only")
    if "base" in model_path.name.casefold():
        raise ValueError("recruitment capture requires matching post-trained weights; Base checkpoints are forbidden")
    weight_files = [*model_path.glob("*.safetensors"), *model_path.glob("*.bin")]
    if not weight_files:
        raise FileNotFoundError("recruitment capture model directory has no local weight shard")
    if any(row.get("capture_final_only_required") is not True for row in rows):
        raise ValueError("recruitment capture row is missing the final-only contract")
    if any(not row.get("label_sidecar_id") for row in rows):
        raise ValueError("recruitment capture row is missing its label-sidecar key")


def pending_padded_tokens(items: list[dict[str, Any]]) -> int:
    if not items:
        return 0
    return max(len(item["full_ids"]) for item in items) * len(items)


def should_flush_pending(items: list[dict[str, Any]], *, batch_size: int, max_batch_tokens: int) -> bool:
    if len(items) >= batch_size:
        return True
    return max_batch_tokens > 0 and pending_padded_tokens(items) >= max_batch_tokens


def would_exceed_padded_budget(
    items: list[dict[str, Any]], candidate: dict[str, Any], *, max_batch_tokens: int
) -> bool:
    if not items or max_batch_tokens <= 0:
        return False
    candidate_length = len(candidate["full_ids"])
    padded_tokens = max(max(len(item["full_ids"]) for item in items), candidate_length) * (len(items) + 1)
    return padded_tokens > max_batch_tokens


def resolve_mixer_types(model: Any, layers: list[int]) -> tuple[dict[int, str], int | None]:
    config = getattr(model, "config", None)
    text_config = getattr(config, "text_config", config)
    layer_types = list(getattr(text_config, "layer_types", []) or [])
    full_attention_interval = getattr(text_config, "full_attention_interval", None)
    mixer_types = {
        layer: str(layer_types[layer]) if 0 <= layer < len(layer_types) else "unknown"
        for layer in layers
    }
    return mixer_types, int(full_attention_interval) if full_attention_interval is not None else None


def select_device(torch: Any, requested: str, min_cuda_free_mb: int) -> tuple[Any, dict[str, Any]]:
    if requested == "cpu":
        return torch.device("cpu"), {"requested_device": requested, "selected_device": "cpu", "cuda_available": torch.cuda.is_available()}
    cuda_available = bool(torch.cuda.is_available())
    if not cuda_available:
        if requested == "cuda":
            raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false")
        return torch.device("cpu"), {"requested_device": requested, "selected_device": "cpu", "cuda_available": False}
    free_bytes, total_bytes = torch.cuda.mem_get_info()
    free_mb = int(free_bytes // (1024 * 1024))
    total_mb = int(total_bytes // (1024 * 1024))
    if requested == "cuda" or free_mb >= min_cuda_free_mb:
        return torch.device("cuda"), {
            "requested_device": requested,
            "selected_device": "cuda",
            "cuda_available": True,
            "cuda_free_mb": free_mb,
            "cuda_total_mb": total_mb,
            "min_cuda_free_mb": min_cuda_free_mb,
        }
    return torch.device("cpu"), {
        "requested_device": requested,
        "selected_device": "cpu",
        "cuda_available": True,
        "cuda_free_mb": free_mb,
        "cuda_total_mb": total_mb,
        "min_cuda_free_mb": min_cuda_free_mb,
        "fallback_reason": "cuda_free_below_threshold",
    }


def resolve_dtype(torch: Any, dtype_name: str, device: Any) -> Any:
    if dtype_name == "float16":
        return torch.float16
    if dtype_name == "float32":
        return torch.float32
    if str(device) == "cuda":
        return torch.float16
    return "auto"


def build_model_load_plan(
    torch_module: Any,
    bitsandbytes_config: Any,
    *,
    dtype: Any,
    target_device: Any,
    direct_device_load_requested: bool,
    auto_device_map_requested: bool,
    load_in_4bit_requested: bool,
    cuda_model_budget_mb: int,
    cpu_model_budget_mb: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if direct_device_load_requested and (auto_device_map_requested or load_in_4bit_requested):
        raise ValueError("--direct-device-load cannot be combined with --auto-device-map or --load-in-4bit")
    cuda_selected = str(target_device).startswith("cuda")
    if load_in_4bit_requested and not cuda_selected:
        raise RuntimeError("--load-in-4bit requires CUDA selection")
    direct_device_load = bool(direct_device_load_requested and cuda_selected)
    auto_device_map = bool(auto_device_map_requested and cuda_selected)
    load_in_4bit = bool(load_in_4bit_requested and cuda_selected)
    load_kwargs: dict[str, Any] = {
        "torch_dtype": dtype,
        "low_cpu_mem_usage": True,
        "trust_remote_code": True,
        "local_files_only": True,
    }
    if load_in_4bit:
        load_kwargs["quantization_config"] = bitsandbytes_config(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch_module.float16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
        if auto_device_map:
            load_kwargs["device_map"] = "auto"
            load_kwargs["max_memory"] = {
                0: f"{cuda_model_budget_mb}MiB",
                "cpu": f"{cpu_model_budget_mb}MiB",
            }
        else:
            load_kwargs["device_map"] = {"": "cuda:0"}
    elif direct_device_load:
        load_kwargs["device_map"] = {"": "cuda:0"}
    elif auto_device_map:
        load_kwargs["device_map"] = "auto"
        load_kwargs["max_memory"] = {
            0: f"{cuda_model_budget_mb}MiB",
            "cpu": f"{cpu_model_budget_mb}MiB",
        }
    return load_kwargs, {
        "direct_device_load": direct_device_load,
        "auto_device_map": auto_device_map,
        "load_in_4bit": load_in_4bit,
        "weight_quantization": "bitsandbytes_nf4_double_quant" if load_in_4bit else "none",
    }


def main() -> int:
    args = parse_args()
    if args.batch_size < 1:
        raise ValueError("--batch-size must be at least 1")
    if args.direct_device_load and (args.auto_device_map or args.load_in_4bit):
        raise ValueError("--direct-device-load cannot be combined with --auto-device-map or --load-in-4bit")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    layers = parse_layer_list(args.layer, args.layers)
    single_layer = len(layers) == 1
    event_log = args.out_dir / "events.jsonl"
    summary_path = args.out_dir / "summary.json"
    vector_paths = {layer: layer_vector_path(args.out_dir, layer) for layer in layers}
    index_paths = {layer: layer_index_path(args.out_dir, layer, single_layer=single_layer) for layer in layers}
    append_event(
        event_log,
        {
            "event": "start",
            "run_id": args.run_id,
            "model": str(args.model),
            "data": str(args.data),
            "layers": layers,
            "checkpoint_interval_rollouts": args.checkpoint_interval_rollouts,
            "batch_size": args.batch_size,
            "max_batch_tokens": args.max_batch_tokens,
            "emit_token_rows": bool(args.emit_token_rows),
            "load_in_4bit": bool(args.load_in_4bit),
        },
    )

    model = None
    tokenizer = None
    torch = None
    try:
        import numpy as np  # noqa: PLC0415
        import torch as torch_module  # noqa: PLC0415
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig  # noqa: PLC0415

        torch = torch_module
        rows = read_jsonl(args.data)
        source_rows = len(rows)
        if args.limit_rollouts > 0:
            rows = rows[: args.limit_rollouts]
        if args.max_batch_tokens > 0:
            rows.sort(key=estimated_rollout_context_length)
        capture_source_contract = source_contract(rows)
        validate_recruitment_capture_preflight(args.model, rows, final_only=bool(args.final_only))
        append_event(event_log, {"event": "imports_complete", "rollouts": len(rows), "final_only": bool(args.final_only), "layers": layers})
        tokenizer = AutoTokenizer.from_pretrained(str(args.model), trust_remote_code=True, local_files_only=True)
        pad_token_id = tokenizer.pad_token_id
        if pad_token_id is None:
            pad_token_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
        append_event(event_log, {"event": "tokenizer_loaded", "pad_token_id": int(pad_token_id)})
        target_device, device_info = select_device(torch, args.device, args.min_cuda_free_mb)
        dtype = resolve_dtype(torch, args.torch_dtype, target_device)
        append_event(event_log, {"event": "device_selected", **device_info, "torch_dtype": str(dtype)})
        load_kwargs, load_plan = build_model_load_plan(
            torch,
            BitsAndBytesConfig,
            dtype=dtype,
            target_device=target_device,
            direct_device_load_requested=bool(args.direct_device_load),
            auto_device_map_requested=bool(args.auto_device_map),
            load_in_4bit_requested=bool(args.load_in_4bit),
            cuda_model_budget_mb=args.cuda_model_budget_mb,
            cpu_model_budget_mb=args.cpu_model_budget_mb,
        )
        direct_device_load = bool(load_plan["direct_device_load"])
        auto_device_map = bool(load_plan["auto_device_map"])
        load_in_4bit = bool(load_plan["load_in_4bit"])
        weight_quantization = str(load_plan["weight_quantization"])
        model = AutoModelForCausalLM.from_pretrained(str(args.model), **load_kwargs)
        if not direct_device_load and not auto_device_map and not load_in_4bit:
            model.to(target_device)
        model.eval()
        device = model.get_input_embeddings().weight.device
        mixer_types_by_layer, full_attention_interval = resolve_mixer_types(model, layers)
        append_event(
            event_log,
            {
                "event": "model_loaded",
                "device": str(device),
                "direct_device_load": direct_device_load,
                "auto_device_map": auto_device_map,
                "load_in_4bit": load_in_4bit,
                "weight_quantization": weight_quantization,
                "hf_device_map": getattr(model, "hf_device_map", None),
                "mixer_types_by_layer": {str(layer): value for layer, value in mixer_types_by_layer.items()},
                "full_attention_interval": full_attention_interval,
            },
        )

        vectors_by_layer: dict[int, list[Any]] = {layer: [] for layer in layers}
        index_rows_by_layer: dict[int, list[dict[str, Any]]] = {layer: [] for layer in layers}
        token_vectors_by_layer: dict[int, list[Any]] = {layer: [] for layer in layers}
        token_index_rows_by_layer: dict[int, list[dict[str, Any]]] = {layer: [] for layer in layers}
        token_row_counts_by_layer: dict[int, int] = {layer: 0 for layer in layers}
        token_chunk_paths_by_layer: dict[int, list[str]] = {layer: [] for layer in layers}
        token_chunk_index = 0
        hidden_sizes_by_layer: dict[int, int] = {}
        layers_validated = False
        pending_items: list[dict[str, Any]] = []
        forward_passes = 0
        captured_assistant_turns = 0
        max_observed_padded_batch_tokens = 0
        over_budget_batch_count = 0
        for rollout_index, rollout in enumerate(rows, start=1):
            turns = rollout["turns"]
            total_assistant_turns = assistant_turn_count(turns)
            assistant_positions = [total_assistant_turns] if args.final_only else list(range(1, total_assistant_turns + 1))
            for assistant_position in assistant_positions:
                prefix, full, turn = render_prefix_and_full(turns, assistant_position)
                prefix_ids = tokenizer.encode(prefix)
                full_ids = tokenizer.encode(full)
                if len(full_ids) > args.max_length:
                    raise ValueError(f"{rollout['rollout_id']} assistant {assistant_position}: {len(full_ids)} tokens exceeds max_length {args.max_length}")
                token_start = common_prefix_length(prefix_ids, full_ids)
                token_count = len(full_ids) - token_start
                if token_count <= 0:
                    raise ValueError(f"{rollout['rollout_id']} assistant {assistant_position}: empty assistant token span")
                capture_item = {
                    "rollout": rollout,
                    "turn": turn,
                    "assistant_position": assistant_position,
                    "total_assistant_turns": total_assistant_turns,
                    "full_ids": full_ids,
                    "token_start": token_start,
                    "token_end": len(full_ids),
                    "token_count": token_count,
                    "prompt_chars": len(prefix),
                }
                defer_candidate = would_exceed_padded_budget(
                    pending_items,
                    capture_item,
                    max_batch_tokens=args.max_batch_tokens,
                )
                if not defer_candidate:
                    pending_items.append(capture_item)
                if defer_candidate or should_flush_pending(
                    pending_items, batch_size=args.batch_size, max_batch_tokens=args.max_batch_tokens
                ):
                    batch_count = len(pending_items)
                    padded_batch_tokens = pending_padded_tokens(pending_items)
                    max_observed_padded_batch_tokens = max(max_observed_padded_batch_tokens, padded_batch_tokens)
                    if args.max_batch_tokens > 0 and padded_batch_tokens > args.max_batch_tokens:
                        over_budget_batch_count += 1
                    layers_validated = capture_batch(
                        torch_module=torch,
                        model=model,
                        device=device,
                        layers=layers,
                        capture_items=pending_items,
                        pad_token_id=int(pad_token_id),
                        vectors_by_layer=vectors_by_layer,
                        index_rows_by_layer=index_rows_by_layer,
                        hidden_sizes_by_layer=hidden_sizes_by_layer,
                        mixer_types_by_layer=mixer_types_by_layer,
                        weight_quantization=weight_quantization,
                        layers_validated=layers_validated,
                        emit_token_rows=bool(args.emit_token_rows),
                        token_vectors_by_layer=token_vectors_by_layer,
                        token_index_rows_by_layer=token_index_rows_by_layer,
                        token_row_counts_by_layer=token_row_counts_by_layer,
                    )
                    forward_passes += 1
                    captured_assistant_turns += batch_count
                    append_event(
                        event_log,
                        {
                            "event": "assistant_turn_batch_captured",
                            "batch_size": batch_count,
                            "padded_batch_tokens": padded_batch_tokens,
                            "forward_passes": forward_passes,
                            "captured_assistant_turns": captured_assistant_turns,
                            "layers": layers,
                        },
                    )
                    pending_items = [capture_item] if defer_candidate else []
                    gc.collect()
            if args.checkpoint_interval_rollouts > 0 and rollout_index % args.checkpoint_interval_rollouts == 0:
                if pending_items:
                    batch_count = len(pending_items)
                    padded_batch_tokens = pending_padded_tokens(pending_items)
                    max_observed_padded_batch_tokens = max(max_observed_padded_batch_tokens, padded_batch_tokens)
                    if args.max_batch_tokens > 0 and padded_batch_tokens > args.max_batch_tokens:
                        over_budget_batch_count += 1
                    layers_validated = capture_batch(
                        torch_module=torch,
                        model=model,
                        device=device,
                        layers=layers,
                        capture_items=pending_items,
                        pad_token_id=int(pad_token_id),
                        vectors_by_layer=vectors_by_layer,
                        index_rows_by_layer=index_rows_by_layer,
                        hidden_sizes_by_layer=hidden_sizes_by_layer,
                        mixer_types_by_layer=mixer_types_by_layer,
                        weight_quantization=weight_quantization,
                        layers_validated=layers_validated,
                        emit_token_rows=bool(args.emit_token_rows),
                        token_vectors_by_layer=token_vectors_by_layer,
                        token_index_rows_by_layer=token_index_rows_by_layer,
                        token_row_counts_by_layer=token_row_counts_by_layer,
                    )
                    forward_passes += 1
                    captured_assistant_turns += batch_count
                    append_event(
                        event_log,
                        {
                            "event": "assistant_turn_batch_captured",
                            "batch_size": batch_count,
                            "padded_batch_tokens": padded_batch_tokens,
                            "forward_passes": forward_passes,
                            "captured_assistant_turns": captured_assistant_turns,
                            "layers": layers,
                            "reason": "checkpoint_flush",
                        },
                    )
                    pending_items = []
                    gc.collect()
                flush_layer_outputs(
                    np,
                    vector_paths=vector_paths,
                    index_paths=index_paths,
                    vectors_by_layer=vectors_by_layer,
                    index_rows_by_layer=index_rows_by_layer,
                )
                if args.emit_token_rows:
                    token_chunk_index = flush_token_chunks(
                        np,
                        out_dir=args.out_dir,
                        chunk_index=token_chunk_index,
                        token_vectors_by_layer=token_vectors_by_layer,
                        token_index_rows_by_layer=token_index_rows_by_layer,
                        token_chunk_paths_by_layer=token_chunk_paths_by_layer,
                    )

        if pending_items:
            batch_count = len(pending_items)
            padded_batch_tokens = pending_padded_tokens(pending_items)
            max_observed_padded_batch_tokens = max(max_observed_padded_batch_tokens, padded_batch_tokens)
            if args.max_batch_tokens > 0 and padded_batch_tokens > args.max_batch_tokens:
                over_budget_batch_count += 1
            layers_validated = capture_batch(
                torch_module=torch,
                model=model,
                device=device,
                layers=layers,
                capture_items=pending_items,
                pad_token_id=int(pad_token_id),
                vectors_by_layer=vectors_by_layer,
                index_rows_by_layer=index_rows_by_layer,
                hidden_sizes_by_layer=hidden_sizes_by_layer,
                mixer_types_by_layer=mixer_types_by_layer,
                weight_quantization=weight_quantization,
                layers_validated=layers_validated,
                emit_token_rows=bool(args.emit_token_rows),
                token_vectors_by_layer=token_vectors_by_layer,
                token_index_rows_by_layer=token_index_rows_by_layer,
                token_row_counts_by_layer=token_row_counts_by_layer,
            )
            forward_passes += 1
            captured_assistant_turns += batch_count
            append_event(
                event_log,
                {
                    "event": "assistant_turn_batch_captured",
                    "batch_size": batch_count,
                    "padded_batch_tokens": padded_batch_tokens,
                    "forward_passes": forward_passes,
                    "captured_assistant_turns": captured_assistant_turns,
                    "layers": layers,
                    "reason": "final_flush",
                },
            )
            pending_items = []
            gc.collect()

        flush_layer_outputs(
            np,
            vector_paths=vector_paths,
            index_paths=index_paths,
            vectors_by_layer=vectors_by_layer,
            index_rows_by_layer=index_rows_by_layer,
        )
        if args.emit_token_rows:
            token_chunk_index = flush_token_chunks(
                np,
                out_dir=args.out_dir,
                chunk_index=token_chunk_index,
                token_vectors_by_layer=token_vectors_by_layer,
                token_index_rows_by_layer=token_index_rows_by_layer,
                token_chunk_paths_by_layer=token_chunk_paths_by_layer,
            )
        matrix_shapes: dict[str, list[int]] = {}
        for layer in layers:
            if not vectors_by_layer[layer]:
                raise ValueError(f"no vectors captured for layer {layer}")
            matrix_shapes[str(layer)] = [len(vectors_by_layer[layer]), hidden_sizes_by_layer[layer]]
        representative_layer = layers[0]
        representative_rows = index_rows_by_layer[representative_layer]
        final_rows = sum(1 for row in representative_rows if row["is_final_assistant"])
        vector_rows_by_layer = {str(layer): len(vectors_by_layer[layer]) for layer in layers}
        index_rows_by_layer_counts = {str(layer): len(index_rows_by_layer[layer]) for layer in layers}
        outputs: dict[str, Any] = {
            "activation_vectors_by_layer": {str(layer): str(path) for layer, path in vector_paths.items()},
            "self_mode_vector_index_by_layer": {str(layer): str(path) for layer, path in index_paths.items()},
            "events": str(event_log),
            "summary": str(summary_path),
        }
        if args.emit_token_rows:
            outputs["token_activation_chunks_by_layer"] = {
                str(layer): paths for layer, paths in token_chunk_paths_by_layer.items()
            }
        if single_layer:
            only_layer = layers[0]
            outputs["activation_vectors"] = str(vector_paths[only_layer])
            outputs["self_mode_vector_index"] = str(index_paths[only_layer])
        summary = {
            "run_id": args.run_id,
            "status": "completed",
            "generated_at_utc": utc_now(),
            "model_path": str(args.model),
            "source_contract": capture_source_contract,
            "model_checkpoint_role": (
                "post_trained_family_match_required"
                if capture_source_contract == "recruitment_label_separated"
                else "legacy_source_specific"
            ),
            "device": str(device),
            "requested_device": args.device,
            "device_info": device_info,
            "torch_dtype": str(dtype),
            "direct_device_load": direct_device_load,
            "auto_device_map": auto_device_map,
            "load_in_4bit": load_in_4bit,
            "weight_quantization": weight_quantization,
            "quantized_weight_capture": load_in_4bit,
            "cuda_model_budget_mb": args.cuda_model_budget_mb if auto_device_map else None,
            "cpu_model_budget_mb": args.cpu_model_budget_mb if auto_device_map else None,
            "hf_device_map": getattr(model, "hf_device_map", None),
            "layer": args.layer,
            "layers": layers,
            "active_layers": layers,
            "activation_site": "post_block_residual",
            "hidden_size": hidden_sizes_by_layer[representative_layer],
            "hidden_sizes_by_layer": {str(layer): hidden_sizes_by_layer[layer] for layer in layers},
            "mixer_types_by_layer": {str(layer): mixer_types_by_layer[layer] for layer in layers},
            "full_attention_interval": full_attention_interval,
            "pooling": "mean_over_assistant_turn_tokens",
            "source_rollout_rows": source_rows,
            "captured_rollouts": len(rows),
            "self_mode_vector_rows": vector_rows_by_layer[str(representative_layer)],
            "self_mode_vector_rows_by_layer": vector_rows_by_layer,
            "index_rows_by_layer": index_rows_by_layer_counts,
            "total_vector_rows_all_layers": sum(vector_rows_by_layer.values()),
            "matrix_shapes_by_layer": matrix_shapes,
            "final_assistant_rows": final_rows,
            "final_only": bool(args.final_only),
            "batch_size": args.batch_size,
            "max_batch_tokens": args.max_batch_tokens,
            "max_observed_padded_batch_tokens": max_observed_padded_batch_tokens,
            "over_budget_batch_count": over_budget_batch_count,
            "token_budget_policy": "pre_admission_padded_tokens; an over-budget singleton is allowed",
            "rollout_order": "estimated_context_length_ascending" if args.max_batch_tokens > 0 else "source_order",
            "forward_passes": forward_passes,
            "captured_assistant_turns": captured_assistant_turns,
            "emit_token_rows": bool(args.emit_token_rows),
            "token_vector_rows_by_layer": {
                str(layer): count for layer, count in token_row_counts_by_layer.items()
            },
            "token_chunk_count": token_chunk_index,
            "checkpoint_interval_rollouts": args.checkpoint_interval_rollouts,
            "sae_trained": False,
            "vpd_parameter_ablation_scored": False,
            "claim_boundary": (
                (
                    "Post-trained residual vectors over benign recruitment capture targets using NF4-quantized linear weights and fp16 compute; behavioral labels remain in a separate sidecar, and this is not a full-precision checkpoint-family replication or a stable SAE/causal VPD claim."
                    if load_in_4bit
                    else "Post-trained residual vectors over benign recruitment capture targets; behavioral labels remain in a separate sidecar, and no stable SAE or causal VPD claim is made."
                )
                if capture_source_contract == "recruitment_label_separated"
                else (
                    "Qwen 0.8B residual vectors over benign confirmatory dyadic rollouts; no SAE scoring or VPD parameter ablation in this step."
                    if rows and "condition_id" in rows[0]
                    else "Qwen 0.8B residual vectors over benign adaptive self-mode rollouts; no SAE scoring or VPD parameter ablation in this step."
                )
            ),
            "outputs": outputs,
        }
        write_json(summary_path, summary)
        append_event(event_log, {"event": "complete", "summary": str(summary_path), "rows_by_layer": vector_rows_by_layer})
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
                "load_in_4bit_requested": bool(args.load_in_4bit),
                "claim_boundary": "Run failed before usable self-mode rollout activation claims.",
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
