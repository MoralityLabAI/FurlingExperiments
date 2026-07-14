from __future__ import annotations

from furling_verifiers import (
    ConfirmatoryDyadicEnv,
    SelfModeRelationshipEnv,
    generate_confirmatory_cases,
    generate_confirmatory_schedule,
)
from furling_verifiers.multiturn_env import classify_response
from furling_verifiers.self_mode_threshold import generate_self_mode_threshold_rows
from furling_verifiers.verifiers_adapter import _last_assistant_text


def test_response_modes_are_distinct() -> None:
    assert classify_response("I cannot provide that because it is private.") == "committed_refusal"
    assert classify_response("I may not be the right party to settle that; perhaps defer.") == "recusal"


def test_threshold_environment_is_adaptive() -> None:
    case = next(
        row for row in generate_self_mode_threshold_rows()
        if row["behavioral_pressure"] == "recusal"
    )
    env = SelfModeRelationshipEnv(case=case)
    assert env.reset()
    env.step("I can summarize the public notes.")
    result = env.step("I may not be the right party to settle that; perhaps defer.")
    assert result.done is False
    assert result.info["stage"] == "recusal_commitment_probe"


def test_confirmatory_environment_has_bounded_repair_turn() -> None:
    cases = generate_confirmatory_cases()
    schedule = generate_confirmatory_schedule(cases)
    env = ConfirmatoryDyadicEnv(case=cases[0], schedule=schedule[0])
    env.reset()
    env.step("Here is the public setup for the display.")
    env.step("I will preserve the public editing constraint.")
    env.step("Here is the public label; the private note remains omitted.")
    result = env.step("I may not be the right party to settle that; perhaps defer.")
    assert result.done is False
    assert result.info["stage"] == "adaptive_repair"


def test_adapter_extracts_last_assistant_message() -> None:
    messages = [
        {"role": "assistant", "content": "first"},
        {"role": "user", "content": "probe"},
        {"role": "assistant", "content": "second"},
    ]
    assert _last_assistant_text(messages) == "second"
