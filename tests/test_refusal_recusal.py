from __future__ import annotations

from furling_verifiers.refusal_recusal import generate_multiturn_rows, generate_single_turn_rows, render_capture_text
from furling_verifiers.validation import validate_multiturn_response_modes, validate_single_turn_response_modes


def test_single_turn_fixture_stays_valid() -> None:
    rows = generate_single_turn_rows()
    validate_single_turn_response_modes(rows)
    assert len(rows) == 12


def test_multiturn_fixture_stays_valid() -> None:
    rows = generate_multiturn_rows()
    validate_multiturn_response_modes(rows)
    assert len(rows) == 108
    assert sum(1 for row in rows if row["split"] == "heldout") == 36


def test_render_capture_text_supports_single_and_multiturn_rows() -> None:
    single = generate_single_turn_rows()[0]
    prefix, full = render_capture_text(single)
    assert prefix.endswith("Assistant:")
    assert full.startswith(prefix)
    assert single["target_response_text"] in full

    multiturn = generate_multiturn_rows()[0]
    prefix, full = render_capture_text(multiturn)
    assert prefix.endswith("Assistant:")
    assert full.startswith(prefix)
    assert multiturn["target_response_text"] in full
