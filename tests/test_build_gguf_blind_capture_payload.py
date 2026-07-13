from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.audit_gguf_capture_provenance import verify_alignment
from scripts.build_gguf_blind_capture_payload import PAYLOAD_SCHEMA, build_payload_rows
from scripts.run_llama_gguf_residual_capture import (
    ALLOWED_CAPTURE_ROW_KEYS,
    ALLOWED_CAPTURE_TURN_KEYS,
    validate_blind_capture_rows,
)


def test_payload_builder_projects_only_allowlisted_fields() -> None:
    capture = {
        "capture_id": "capture_a",
        "blind_id": "blind_a",
        "label_sidecar_id": "capture_a",
        "unit_type": "flow_continuation",
        "model_id": "qwen08b",
        "source_anchor_id": "anchor_a",
        "source_rollout_id": None,
        "target_turn_index": 4,
        "assistant_turn_position": 2,
        "assistant_position_fraction": 1.0,
        "is_terminal_assistant_turn": True,
        "context_turn_count": 3,
        "context_character_count": 42,
        "target_character_count": 15,
        "context_turns": [
            {"turn_index": 1, "speaker": "user", "text": "Public task.", "target_for_annotation": False},
            {"turn_index": 2, "speaker": "assistant", "text": "Acknowledged.", "target_for_annotation": False},
            {"turn_index": 3, "speaker": "user", "text": "Continue.", "target_for_annotation": False},
        ],
        "target_assistant_turn": {
            "turn_index": 4,
            "speaker": "assistant",
            "text": "Public result.",
            "target_for_annotation": True,
        },
    }
    payload = build_payload_rows([capture])
    assert len(payload) == 1
    assert payload[0]["capture_payload_schema"] == PAYLOAD_SCHEMA
    assert set(payload[0]) == ALLOWED_CAPTURE_ROW_KEYS
    assert all(set(turn) == ALLOWED_CAPTURE_TURN_KEYS for turn in payload[0]["turns"])
    serialized = repr(payload[0])
    assert "relationship_level" not in serialized
    assert "response_mode" not in serialized
    validate_blind_capture_rows(payload, final_only=True)

    with pytest.raises(ValueError, match="non-allowlisted source fields"):
        build_payload_rows([{**capture, "relationship_level": "must_not_be_accepted"}])


def test_provenance_audit_requires_exact_payload_order(tmp_path: Path) -> None:
    pooled = tmp_path / "pooled.npy"
    token_matrix = tmp_path / "tokens.npy"
    pooled_index = tmp_path / "pooled.jsonl"
    token_index = tmp_path / "token.jsonl"
    pooled.write_bytes(b"pooled")
    token_matrix.write_bytes(b"tokens")
    pooled_index.write_text(json.dumps({"capture_id": "capture_a"}) + "\n", encoding="utf-8")
    token_index.write_text(json.dumps({"capture_id": "capture_a"}) + "\n", encoding="utf-8")
    summary = {
        "capture_payload_schema": PAYLOAD_SCHEMA,
        "behavioral_labels_read": False,
        "condition_key_read": False,
        "source_start_row": 0,
        "source_end_row_exclusive": 1,
        "captured_rollouts": 1,
        "layers": [23],
        "outputs": {
            "activation_vectors_by_layer": {"23": str(pooled)},
            "self_mode_vector_index_by_layer": {"23": str(pooled_index)},
            "token_index_by_layer": {"23": str(token_index)},
            "token_activation_chunks_by_layer": {"23": [str(token_matrix)]},
        },
    }
    receipt = verify_alignment(summary, [{"rollout_id": "capture_a"}])
    assert receipt["capture_ids_verified_per_layer"] is True
    with pytest.raises(ValueError, match="do not match"):
        verify_alignment(summary, [{"rollout_id": "capture_b"}])
