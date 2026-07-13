from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
CAPTURE_PAYLOAD_SCHEMA = "minimal_label_condition_free_v1"


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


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


def resolve_output_path(raw: str) -> Path:
    path = Path(raw)
    return path if path.is_absolute() else ROOT / path


def serialize_output_path(path: Path) -> str:
    resolved = path.resolve()
    return str(resolved.relative_to(ROOT)) if resolved.is_relative_to(ROOT) else str(resolved)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Merge contiguous condition-hidden GGUF capture chunks.")
    parser.add_argument("--summaries", type=Path, nargs="+", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    return parser.parse_args()


def chunk_range(summary: dict[str, Any]) -> tuple[int, int]:
    start = int(summary.get("source_start_row", 0))
    end = int(summary.get("source_end_row_exclusive", start + int(summary["captured_rollouts"])))
    if end - start != int(summary["captured_rollouts"]):
        raise ValueError(f"chunk range {start}:{end} does not match captured_rollouts")
    return start, end


def validate_and_order_chunks(
    summaries: list[tuple[Path, dict[str, Any]]],
) -> list[tuple[Path, dict[str, Any]]]:
    if not summaries:
        raise ValueError("no capture summaries were provided")
    ordered = sorted(summaries, key=lambda item: chunk_range(item[1])[0])
    first = ordered[0][1]
    if first.get("capture_payload_schema") != CAPTURE_PAYLOAD_SCHEMA:
        raise ValueError(f"capture chunks require payload schema {CAPTURE_PAYLOAD_SCHEMA}")
    invariant_fields = (
        "capture_payload_schema",
        "capture_payload_sha256",
        "backend",
        "model_path",
        "weight_quantization",
        "hidden_size",
        "source_contract",
        "layers",
        "mixer_types_by_layer",
        "activation_tensors_by_layer",
    )
    expected_start = chunk_range(first)[0]
    for path, summary in ordered:
        if summary.get("status") != "completed" or summary.get("tokenization_only"):
            raise ValueError(f"{path}: capture chunk is not completed residual output")
        if summary.get("behavioral_labels_read") is not False or summary.get("condition_key_read") is not False:
            raise ValueError(f"{path}: capture chunk did not preserve label/condition separation")
        for field in invariant_fields:
            if summary.get(field) != first.get(field):
                raise ValueError(f"{path}: capture invariant mismatch for {field}")
        start, end = chunk_range(summary)
        if start != expected_start:
            raise ValueError(f"capture chunks are not contiguous: expected start {expected_start}, got {start}")
        expected_start = end
    return ordered


def merge_chunks(
    summaries: list[tuple[Path, dict[str, Any]]],
    *,
    out_dir: Path,
    run_id: str,
) -> dict[str, Any]:
    ordered = validate_and_order_chunks(summaries)
    out_dir.mkdir(parents=True, exist_ok=True)
    first = ordered[0][1]
    layers = [int(value) for value in first["layers"]]
    start_row = chunk_range(first)[0]
    end_row = chunk_range(ordered[-1][1])[1]
    outputs: dict[str, Any] = {
        "activation_vectors_by_layer": {},
        "self_mode_vector_index_by_layer": {},
        "token_activation_chunks_by_layer": {},
        "token_index_by_layer": {},
    }
    input_hashes = {str(path): file_sha256(path) for path, _ in ordered}
    capture_ids_reference: list[str] | None = None
    total_token_rows_by_layer: dict[str, int] = {}
    for layer in layers:
        pooled_matrices = []
        pooled_rows: list[dict[str, Any]] = []
        token_rows: list[dict[str, Any]] = []
        token_chunk_paths: list[str] = []
        pooled_offset = 0
        token_offset = 0
        for _, summary in ordered:
            raw_pooled = summary["outputs"]["activation_vectors_by_layer"][str(layer)]
            pooled_path = resolve_output_path(raw_pooled)
            matrix = np.load(pooled_path, mmap_mode="r")
            raw_index = summary["outputs"]["self_mode_vector_index_by_layer"][str(layer)]
            chunk_pooled_rows = read_jsonl(resolve_output_path(raw_index))
            if matrix.shape[0] != len(chunk_pooled_rows):
                raise ValueError(f"layer {layer}: pooled matrix/index row mismatch")
            pooled_matrices.append(np.asarray(matrix, dtype=np.float32))
            for row in chunk_pooled_rows:
                pooled_rows.append({**row, "row_id": int(row["row_id"]) + pooled_offset})
            pooled_offset += len(chunk_pooled_rows)

            raw_token_paths = summary["outputs"].get("token_activation_chunks_by_layer", {}).get(str(layer), [])
            raw_token_index = summary["outputs"].get("token_index_by_layer", {}).get(str(layer))
            if not raw_token_paths or not raw_token_index:
                raise ValueError(f"layer {layer}: token activation output is missing")
            chunk_token_rows = read_jsonl(resolve_output_path(raw_token_index))
            chunk_token_count = 0
            for raw_token_path in raw_token_paths:
                resolved = resolve_output_path(raw_token_path)
                token_chunk_paths.append(serialize_output_path(resolved))
                chunk_token_count += int(np.load(resolved, mmap_mode="r").shape[0])
            if chunk_token_count != len(chunk_token_rows):
                raise ValueError(f"layer {layer}: token matrix/index row mismatch")
            for row in chunk_token_rows:
                token_rows.append({**row, "row_id": int(row["row_id"]) + token_offset})
            token_offset += len(chunk_token_rows)

        merged_pooled = np.concatenate(pooled_matrices, axis=0)
        pooled_path = out_dir / f"activation_vectors_layer_{layer}.npy"
        pooled_index_path = out_dir / f"self_mode_vector_index_layer_{layer}.jsonl"
        token_index_path = out_dir / f"token_index_layer_{layer}.jsonl"
        np.save(pooled_path, merged_pooled)
        write_jsonl(pooled_index_path, pooled_rows)
        write_jsonl(token_index_path, token_rows)
        capture_ids = [str(row["capture_id"]) for row in pooled_rows]
        if len(capture_ids) != len(set(capture_ids)):
            raise ValueError(f"layer {layer}: duplicate capture ids")
        if capture_ids_reference is None:
            capture_ids_reference = capture_ids
        elif capture_ids != capture_ids_reference:
            raise ValueError(f"layer {layer}: capture order differs across layers")
        outputs["activation_vectors_by_layer"][str(layer)] = serialize_output_path(pooled_path)
        outputs["self_mode_vector_index_by_layer"][str(layer)] = serialize_output_path(pooled_index_path)
        outputs["token_activation_chunks_by_layer"][str(layer)] = token_chunk_paths
        outputs["token_index_by_layer"][str(layer)] = serialize_output_path(token_index_path)
        total_token_rows_by_layer[str(layer)] = len(token_rows)

    total_evaluated_tokens = 0
    for _, summary in ordered:
        if "total_evaluated_tokens" in summary:
            total_evaluated_tokens += int(summary["total_evaluated_tokens"])
        else:
            layer = str(layers[0])
            index_path = resolve_output_path(summary["outputs"]["self_mode_vector_index_by_layer"][layer])
            total_evaluated_tokens += sum(int(row["full_token_count"]) for row in read_jsonl(index_path))
    artifact = {
        "run_id": run_id,
        "status": "completed",
        "merge_only": True,
        "source_summaries": [str(path) for path, _ in ordered],
        "source_summary_sha256": input_hashes,
        "source_start_row": start_row,
        "source_end_row_exclusive": end_row,
        "source_rollout_rows": int(first["source_rollout_rows"]),
        "captured_rollouts": end_row - start_row,
        "layers": layers,
        "active_layers": layers,
        "hidden_size": int(first["hidden_size"]),
        "hidden_sizes_by_layer": first["hidden_sizes_by_layer"],
        "mixer_types_by_layer": first["mixer_types_by_layer"],
        "activation_tensors_by_layer": first["activation_tensors_by_layer"],
        "activation_site": first["activation_site"],
        "pooling": first["pooling"],
        "backend": first["backend"],
        "model_path": first["model_path"],
        "model_checkpoint_role": first["model_checkpoint_role"],
        "weight_quantization": first["weight_quantization"],
        "source_contract": first["source_contract"],
        "capture_payload_schema": first["capture_payload_schema"],
        "capture_payload_path": first.get("capture_payload_path"),
        "capture_payload_sha256": first["capture_payload_sha256"],
        "total_evaluated_tokens": total_evaluated_tokens,
        "self_mode_vector_rows_by_layer": {str(layer): end_row - start_row for layer in layers},
        "token_vector_rows_by_layer": total_token_rows_by_layer,
        "emit_token_rows": True,
        "behavioral_labels_read": False,
        "condition_key_read": False,
        "sae_trained": False,
        "vpd_parameter_ablation_scored": False,
        "outputs": outputs,
        "claim_boundary": "Merged Q4_K_M GGUF post-block residual chunks over benign condition-hidden prefixes. Token matrices remain chunked, labels remain separate, and no full-precision replication, stable SAE, behavioral effect, self-model, consciousness, or causal VPD claim is made.",
    }
    write_json(out_dir / "summary.json", artifact)
    return artifact


def main() -> int:
    args = parse_args()
    artifact = merge_chunks(
        [(path, read_json(path)) for path in args.summaries],
        out_dir=args.out_dir,
        run_id=args.run_id,
    )
    print(f"merged {artifact['captured_rollouts']} capture rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
