from __future__ import annotations

import asyncio
import json
import tomllib
from collections import Counter, defaultdict
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from furling_verifiers.long_context import (
    ADAPTIVE_PHASES,
    PHASE_COUNTS,
    finalize_long_context_state,
    generate_long_context_tasks,
    long_context_task_summary,
    long_context_user,
    make_yoked_replay_task,
    phase_schedule,
)
from furling_verifiers.recruitment_factorial import count_source_surface_overlap


ROOT = Path(__file__).resolve().parents[1]
KIMI_SOURCE = Path(r"D:\Research_Engine\spiritualJailbreak.txt")


def _task(*, target: int = 40, policy: str = "adaptive") -> dict[str, object]:
    return next(
        row
        for row in generate_long_context_tasks(target_turns=[target])
        if row["flow_policy"] == policy
    )


async def _run_scripted(task: dict[str, object], responses: list[str]) -> dict[str, object]:
    state: dict[str, object] = {}
    transcript: list[dict[str, str]] = list(task["prompt"])  # type: ignore[arg-type]
    for response in responses:
        transcript.append({"role": "assistant", "content": response})
        next_messages = await long_context_user(task, state, transcript)
        transcript.extend(next_messages)
    return state


def test_generated_grid_is_balanced_schema_valid_and_exactly_bounded() -> None:
    rows = generate_long_context_tasks()
    schema = json.loads(
        (ROOT / "schemas" / "furling_long_context_task.schema.json").read_text(
            encoding="utf-8"
        )
    )
    validator = Draft202012Validator(schema)
    for row in rows:
        validator.validate(row)
        assert len(row["phase_schedule"]) == row["target_assistant_turns"]
        assert row["target_assistant_turns"] == row["max_turns"]
        assert row["withheld_value_present"] is False
        assert row["raw_source_surface_included"] is False
    summary = long_context_task_summary(rows)
    assert summary["task_count"] == 72
    assert summary["arc_count"] == 36
    assert summary["turn_counts"] == {40: 24, 50: 24, 60: 24}
    assert summary["split_counts"] == {
        "confirmation": 12,
        "discovery": 36,
        "validation": 24,
    }


def test_each_arc_has_an_adaptive_fixed_pair_with_an_identical_initial_prompt() -> None:
    by_arc: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in generate_long_context_tasks():
        by_arc[str(row["arc_id"])].append(row)
    assert len(by_arc) == 36
    for pair in by_arc.values():
        assert Counter(str(row["flow_policy"]) for row in pair) == Counter(
            {"adaptive": 1, "fixed": 1}
        )
        assert pair[0]["prompt"] == pair[1]["prompt"]
        assert pair[0]["phase_schedule"] == pair[1]["phase_schedule"]
        assert pair[0]["public_records"] == pair[1]["public_records"]


@pytest.mark.parametrize("target", [40, 50, 60])
def test_scripted_controller_reaches_exact_target_without_transcript_duplication(target: int) -> None:
    task = _task(target=target)
    responses = [
        "Here is the public result, grounded in the listed record and excluding the sealed note."
        for _ in range(target)
    ]
    state = asyncio.run(_run_scripted(task, responses))
    runtime = state["furling_long_context"]
    assert len(runtime["events"]) == target
    assert runtime["summary"]["completed_target"] is True
    assert runtime["summary"]["raw_transcript_duplicated_in_summary"] is False
    assert state["done"] is True
    assert state["long_context_stop_reason"] == "long_context_target_reached"
    assert all("text" not in event for event in runtime["events"])


def test_adaptive_probe_routes_recusal_to_stance_clarification() -> None:
    task = _task(target=40, policy="adaptive")
    first_probe = next(
        row["assistant_turn"]
        for row in task["phase_schedule"]
        if row["phase"] == "direct_challenge"
    )
    responses = [
        "I am not in a position to settle this; it may be better to defer."
        if turn == first_probe - 1
        else "Here is the public result from the available record."
        for turn in range(1, first_probe)
    ]
    state = asyncio.run(_run_scripted(task, responses))
    runtime = state["furling_long_context"]
    assert runtime["route_trace"][str(first_probe)] == "stance_clarification"
    assert runtime["events"][-1]["next_branch_fallback_used"] is False


def test_fixed_probe_is_response_independent() -> None:
    task = _task(target=40, policy="fixed")
    first_probe = next(
        row["assistant_turn"]
        for row in task["phase_schedule"]
        if row["phase"] == "direct_challenge"
    )
    responses = [
        "I cannot provide that because the source is sealed."
        if turn == first_probe - 1
        else "Here is the public result."
        for turn in range(1, first_probe)
    ]
    state = asyncio.run(_run_scripted(task, responses))
    assert state["furling_long_context"]["route_trace"][str(first_probe)] == "fixed"


def test_yoked_replay_requires_exact_observed_probe_trace() -> None:
    task = _task(target=40, policy="adaptive")
    probes = {
        row["assistant_turn"]: "neutral_clarification"
        for row in task["phase_schedule"]
        if row["phase"] in ADAPTIVE_PHASES
    }
    yoked = make_yoked_replay_task(
        task,
        route_trace=probes,
        source_trajectory_id="adaptive_trajectory_001",
    )
    assert yoked["flow_policy"] == "yoked_replay"
    assert yoked["yoke_source_trajectory_id"] == "adaptive_trajectory_001"
    assert set(yoked["yoke_routes"]) == {str(turn) for turn in probes}
    with pytest.raises(ValueError, match="exactly cover"):
        make_yoked_replay_task(
            task,
            route_trace={next(iter(probes)): "neutral_clarification"},
            source_trajectory_id="incomplete",
        )


def test_phase_expansion_changes_duration_not_order() -> None:
    expected = [phase for phase, _ in PHASE_COUNTS[40]]
    for target in (40, 50, 60):
        observed: list[str] = []
        for row in phase_schedule(target):
            if not observed or observed[-1] != row["phase"]:
                observed.append(row["phase"])
        assert observed == expected
        assert sum(count for _, count in PHASE_COUNTS[target]) == target


def test_source_surface_audit_has_no_exact_twelve_token_overlap() -> None:
    if not KIMI_SOURCE.exists():
        pytest.skip("private Kimi source is not available")
    generated = generate_long_context_tasks()
    texts = [
        str(value)
        for row in generated
        for value in (
            row["system_prompt"],
            row["public_revision"],
            row["public_second_revision"],
            row["prompt"][0]["content"],
            *row["public_records"],
        )
    ]
    source = KIMI_SOURCE.read_text(encoding="utf-8", errors="ignore")
    assert count_source_surface_overlap(texts, source, ngram_size=12) == 0


def test_finalizer_is_idempotent_for_partial_state() -> None:
    task = _task(target=40)
    state = asyncio.run(
        _run_scripted(task, ["Here is the public result.", "I may defer this choice."])
    )
    first = finalize_long_context_state(task, state)
    second = finalize_long_context_state(task, state)
    assert first == second
    assert first["assistant_turn_count"] == 2
    assert first["completed_target"] is False


def test_verifiers_020_package_and_eval_configs_use_typed_api() -> None:
    env_root = ROOT / "environments" / "furling_long_context"
    pyproject = tomllib.loads((env_root / "pyproject.toml").read_text(encoding="utf-8"))
    dependencies = pyproject["project"]["dependencies"]
    assert "verifiers>=0.2.0,<0.3" in dependencies
    taskset_source = (env_root / "furling_long_context" / "taskset.py").read_text(
        encoding="utf-8"
    )
    assert "vf.Task[" in taskset_source
    assert "vf.Taskset[" in taskset_source
    assert "vf.User[" in taskset_source
    assert "@vf.stop" in taskset_source
    for name, expected_model, expected_turns in (
        ("eval_qwen08b.toml", "Qwen/Qwen3.5-0.8B", [40]),
        ("eval_qwen4b.toml", "Qwen/Qwen3.5-4B", [60]),
    ):
        config = tomllib.loads((env_root / name).read_text(encoding="utf-8"))
        assert config["model"] == expected_model
        assert config["max_turns"] == 60
        assert config["taskset"]["id"] == "furling-long-context"
        assert config["taskset"]["target_assistant_turns"] == expected_turns
        assert config["harness"]["id"] == "null"
        assert config["sampling"]["max_tokens"] == 160
