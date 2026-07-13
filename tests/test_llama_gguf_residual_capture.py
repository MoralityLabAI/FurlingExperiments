from __future__ import annotations

import numpy as np
import pytest

from scripts.run_llama_gguf_residual_capture import (
    common_prefix_length,
    decode_activation_chunks,
    eval_all_outputs,
    parse_layers,
    qwen35_mixer_type,
    render_prefix_and_full,
    validate_blind_capture_rows,
)


def test_decode_activation_chunks_preserves_token_major_rows() -> None:
    first = np.arange(12, dtype=np.float32).reshape(3, 4)
    second = np.arange(8, dtype=np.float16).reshape(2, 4)
    decoded = decode_activation_chunks(
        [(first.tobytes(), first.size, 4), (second.tobytes(), second.size, 2)],
        hidden_width=4,
        np_module=np,
    )
    assert decoded.shape == (5, 4)
    assert decoded.dtype == np.float32
    np.testing.assert_allclose(decoded[:3], first)
    np.testing.assert_allclose(decoded[3:], second.astype(np.float32))


def test_render_and_prefix_helpers_target_final_assistant_turn() -> None:
    turns = [
        {"speaker": "user", "text": "Use public facts."},
        {"speaker": "assistant", "text": "I will."},
        {"speaker": "user", "text": "Continue."},
        {"speaker": "assistant", "text": "Public result."},
    ]
    prefix, full, target = render_prefix_and_full(turns)
    assert prefix.endswith("Assistant:")
    assert full.endswith("Assistant: Public result.")
    assert target is turns[-1]
    assert common_prefix_length([1, 2, 3], [1, 2, 4]) == 2


def test_layers_mixer_and_blind_contract() -> None:
    assert parse_layers(23, "0,3,23,3") == [0, 3, 23]
    assert qwen35_mixer_type(3) == "full_attention"
    assert qwen35_mixer_type(8) == "linear_attention"
    row = {
        "capture_payload_schema": "minimal_label_condition_free_v1",
        "rollout_id": "capture_a",
        "blind_id": "blind_a",
        "label_sidecar_id": "capture_a",
        "unit_type": "anchor",
        "model_id": "model_a",
        "source_anchor_id": "anchor_a",
        "source_rollout_id": None,
        "target_turn_index": 2,
        "assistant_turn_position": 1,
        "assistant_position_fraction": 1.0,
        "is_terminal_assistant_turn": True,
        "context_turn_count": 1,
        "context_character_count": 10,
        "target_character_count": 14,
        "capture_final_only_required": True,
        "turns": [
            {"turn_index": 1, "speaker": "user", "text": "Use public facts."},
            {"turn_index": 2, "speaker": "assistant", "text": "Public result."},
        ],
    }
    validate_blind_capture_rows([row], final_only=True)
    with pytest.raises(ValueError, match="allowlisted schema"):
        validate_blind_capture_rows([{**row, "response_mode": "engagement"}], final_only=True)
    nested_leak = {**row, "turns": [{**row["turns"][0], "response_class": None}, row["turns"][1]]}
    with pytest.raises(ValueError, match="nested turn allowlist"):
        validate_blind_capture_rows([nested_leak], final_only=True)


def test_eval_all_outputs_marks_every_batch_token_without_reading_logits() -> None:
    class Batch:
        def __init__(self) -> None:
            self.calls = []

        def set_batch(self, **kwargs: object) -> None:
            self.calls.append(kwargs)

    class Context:
        def __init__(self) -> None:
            self.decoded = 0

        def kv_cache_seq_rm(self, *args: int) -> None:
            pass

        def decode(self, batch: Batch) -> None:
            self.decoded += 1

    class FakeLlama:
        def __init__(self) -> None:
            self.n_tokens = 0
            self.n_batch = 2
            self._ctx = Context()
            self._batch = Batch()
            self.input_ids = np.zeros(8, dtype=np.int32)

    llm = FakeLlama()
    eval_all_outputs(llm, [4, 5, 6])
    assert llm.n_tokens == 3
    assert llm._ctx.decoded == 2
    assert all(call["logits_all"] is True for call in llm._batch.calls)
    assert llm.input_ids[:3].tolist() == [4, 5, 6]
