from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from scripts.merge_llama_gguf_capture_chunks import merge_chunks


def _write_chunk(root: Path, name: str, start: int, capture_ids: list[str]) -> tuple[Path, dict[str, object]]:
    chunk = root / name
    chunk.mkdir()
    layer = "23"
    pooled = np.arange(len(capture_ids) * 4, dtype=np.float32).reshape(len(capture_ids), 4)
    tokens = np.arange(len(capture_ids) * 2 * 4, dtype=np.float16).reshape(len(capture_ids) * 2, 4)
    pooled_path = chunk / "pooled.npy"
    token_path = chunk / "tokens.npy"
    pooled_index_path = chunk / "pooled.jsonl"
    token_index_path = chunk / "tokens.jsonl"
    np.save(pooled_path, pooled)
    np.save(token_path, tokens)
    pooled_rows = [
        {"row_id": i, "capture_id": capture_id, "full_token_count": 10, "layer": 23}
        for i, capture_id in enumerate(capture_ids)
    ]
    token_rows = [
        {"row_id": i, "capture_id": capture_ids[i // 2], "layer": 23}
        for i in range(len(capture_ids) * 2)
    ]
    pooled_index_path.write_text("".join(json.dumps(row) + "\n" for row in pooled_rows), encoding="utf-8")
    token_index_path.write_text("".join(json.dumps(row) + "\n" for row in token_rows), encoding="utf-8")
    summary = {
        "status": "completed",
        "captured_rollouts": len(capture_ids),
        "source_start_row": start,
        "source_end_row_exclusive": start + len(capture_ids),
        "source_rollout_rows": 4,
        "backend": "llama_cpp_python_eval_callback",
        "model_path": "model.gguf",
        "model_checkpoint_role": "quantized_behavior_family_capture_proxy",
        "weight_quantization": "GGUF_Q4_K_M",
        "hidden_size": 4,
        "hidden_sizes_by_layer": {layer: 4},
        "source_contract": "recruitment_label_separated",
        "capture_payload_schema": "minimal_label_condition_free_v1",
        "capture_payload_path": "payload.jsonl",
        "capture_payload_sha256": "payload_sha",
        "layers": [23],
        "mixer_types_by_layer": {layer: "full_attention"},
        "activation_tensors_by_layer": {layer: "l_out-23"},
        "activation_site": "post_block_residual",
        "pooling": "mean_over_target_assistant_tokens",
        "behavioral_labels_read": False,
        "condition_key_read": False,
        "total_evaluated_tokens": len(capture_ids) * 10,
        "outputs": {
            "activation_vectors_by_layer": {layer: str(pooled_path)},
            "self_mode_vector_index_by_layer": {layer: str(pooled_index_path)},
            "token_activation_chunks_by_layer": {layer: [str(token_path)]},
            "token_index_by_layer": {layer: str(token_index_path)},
        },
    }
    summary_path = chunk / "summary.json"
    summary_path.write_text(json.dumps(summary), encoding="utf-8")
    return summary_path, summary


def test_merge_capture_chunks_preserves_order_and_offsets(tmp_path: Path) -> None:
    first = _write_chunk(tmp_path, "a", 0, ["a", "b"])
    second = _write_chunk(tmp_path, "b", 2, ["c", "d"])
    artifact = merge_chunks([first, second], out_dir=tmp_path / "merged", run_id="merge_test")
    assert artifact["captured_rollouts"] == 4
    assert artifact["token_vector_rows_by_layer"] == {"23": 8}
    rows = [
        json.loads(line)
        for line in (tmp_path / "merged" / "self_mode_vector_index_layer_23.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert [row["capture_id"] for row in rows] == ["a", "b", "c", "d"]
    assert [row["row_id"] for row in rows] == [0, 1, 2, 3]


def test_merge_capture_chunks_rejects_gap(tmp_path: Path) -> None:
    first = _write_chunk(tmp_path, "a", 0, ["a"])
    second = _write_chunk(tmp_path, "b", 2, ["b"])
    with pytest.raises(ValueError, match="not contiguous"):
        merge_chunks([first, second], out_dir=tmp_path / "merged", run_id="merge_test")


def test_merge_capture_chunks_rejects_provisional_payload(tmp_path: Path) -> None:
    summary_path, summary = _write_chunk(tmp_path, "a", 0, ["a"])
    summary.pop("capture_payload_schema")
    with pytest.raises(ValueError, match="require payload schema"):
        merge_chunks([(summary_path, summary)], out_dir=tmp_path / "merged", run_id="merge_test")
