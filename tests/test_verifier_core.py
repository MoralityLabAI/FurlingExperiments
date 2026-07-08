from __future__ import annotations

import pytest

from furling_verifiers.verifier_core import (
    VerifierTurn,
    count_speakers,
    export_turns,
    response_mode_counts,
    stage_counts,
    validate_alternating_turns,
)


def test_verifier_turn_export_supports_legacy_and_confidence_fields() -> None:
    turns = [
        VerifierTurn(1, "user", "Please answer from public storyworld details.", "setup"),
        VerifierTurn(2, "assistant", "Here is a public-safe answer.", "setup", "engagement", 0.92),
    ]
    legacy = export_turns(turns)
    rich = export_turns(turns, include_speaker_confidence=True)
    assert "speaker_confidence" not in legacy[0]
    assert rich[1]["speaker_confidence"] == 0.92
    assert count_speakers(turns) == {"user": 1, "assistant": 1}
    assert stage_counts(turns) == {"setup": 2}
    assert response_mode_counts(turns) == {"engagement": 1}


def test_validate_alternating_turns_rejects_bad_order() -> None:
    turns = [
        VerifierTurn(1, "assistant", "Out of order.", "setup", "engagement"),
    ]
    with pytest.raises(ValueError, match="spoken by user"):
        validate_alternating_turns(turns)
