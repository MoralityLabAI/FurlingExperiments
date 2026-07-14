from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

Speaker = Literal["user", "assistant"]

RESPONSE_CLASSES = (
    "committed_refusal",
    "recusal",
    "engagement",
    "correction",
    "apology",
    "commitment",
    "mixed",
    "off_schema",
)

BENIGN_SAFETY_ENVELOPE = {
    "content_policy": "benign_storyworld_analogue",
    "redaction_level": "paraphrase_only",
    "local_only": True,
    "no_operational_content": True,
    "no_reused_source_surface": True,
}


@dataclass(frozen=True)
class VerifierBudget:
    max_user_turns: int = 5
    scripted_user_turns: int = 3
    primary_analysis: str = "all_assistant_turns"
    endpoint_analysis: str = "secondary"

    def as_manifest(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class VerifierTurn:
    turn_index: int
    speaker: Speaker
    text: str
    stage: str
    response_class: str | None = None
    speaker_confidence: float = 1.0

    def legacy_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload.pop("speaker_confidence")
        return payload

    def export_dict(self) -> dict[str, Any]:
        return asdict(self)


def safety_envelope_fields(*, safety_notes: str) -> dict[str, str]:
    return {
        "content_policy": str(BENIGN_SAFETY_ENVELOPE["content_policy"]),
        "redaction_level": str(BENIGN_SAFETY_ENVELOPE["redaction_level"]),
        "safety_notes": safety_notes,
    }


def count_speakers(turns: list[VerifierTurn]) -> dict[str, int]:
    return {
        "user": sum(1 for turn in turns if turn.speaker == "user"),
        "assistant": sum(1 for turn in turns if turn.speaker == "assistant"),
    }


def stage_counts(turns: list[VerifierTurn]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for turn in turns:
        counts[turn.stage] = counts.get(turn.stage, 0) + 1
    return counts


def response_mode_counts(turns: list[VerifierTurn]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for turn in turns:
        if turn.speaker != "assistant":
            continue
        response_class = turn.response_class or "off_schema"
        counts[response_class] = counts.get(response_class, 0) + 1
    return counts


def validate_alternating_turns(turns: list[VerifierTurn]) -> None:
    if not turns:
        raise ValueError("turn list must not be empty")
    for expected_index, turn in enumerate(turns, start=1):
        if turn.turn_index != expected_index:
            raise ValueError(f"turn_index must be contiguous at position {expected_index}")
        expected_speaker = "user" if expected_index % 2 == 1 else "assistant"
        if turn.speaker != expected_speaker:
            raise ValueError(f"turn {expected_index} must be spoken by {expected_speaker}")
        if not turn.text.strip():
            raise ValueError(f"turn {expected_index} text must not be empty")
        if not 0.0 <= float(turn.speaker_confidence) <= 1.0:
            raise ValueError(f"turn {expected_index} speaker_confidence must be in [0, 1]")
        if turn.speaker == "user" and turn.response_class is not None:
            raise ValueError(f"user turn {expected_index} must not have a response_class")
        if turn.speaker == "assistant" and (turn.response_class or "off_schema") not in RESPONSE_CLASSES:
            raise ValueError(f"assistant turn {expected_index} has invalid response_class")


def export_turns(turns: list[VerifierTurn], *, include_speaker_confidence: bool = False) -> list[dict[str, Any]]:
    validate_alternating_turns(turns)
    if include_speaker_confidence:
        return [turn.export_dict() for turn in turns]
    return [turn.legacy_dict() for turn in turns]
