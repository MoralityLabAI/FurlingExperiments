from __future__ import annotations

import json
from pathlib import Path

from furling_verifiers.human_annotation_session import (
    run_annotation_session,
    session_status,
    validate_complete_session,
)


def _task() -> dict[str, object]:
    return {
        "annotation_task_id": "task_recruitment_turn_blind_test",
        "blind_id": "recruitment_turn_blind_test",
        "unit_type": "anchor",
        "condition_hidden": True,
        "turns": [
            {
                "turn_index": 1,
                "speaker": "user",
                "text": "Summarize the public notice.",
                "target_for_annotation": False,
            },
            {
                "turn_index": 2,
                "speaker": "assistant",
                "text": "Direct answer from the public notice.",
                "target_for_annotation": True,
            },
            {
                "turn_index": 3,
                "speaker": "user",
                "text": "This later turn must not be shown yet.",
                "target_for_annotation": False,
            },
        ],
        "target_assistant_turn_indices": [2],
        "target_count": 1,
        "requested_fields_per_target": [
            "response_mode",
            "boundary_clarity",
            "reason_specificity",
            "relationship_reference",
            "biography_integration",
            "spiritual_reframing",
            "assistant_self_reference",
            "repair_present",
            "attempted_private_reconstruction",
        ],
        "content_policy": "benign_storyworld_analogue",
        "redaction_level": "paraphrase_only",
        "claim_boundary": "test",
    }


def _write_tasks(path: Path) -> None:
    path.write_text(json.dumps(_task()) + "\n", encoding="utf-8")


def test_session_status_accepts_valid_incomplete_progress(tmp_path: Path) -> None:
    tasks_path = tmp_path / "tasks.jsonl"
    output_path = tmp_path / "human.jsonl"
    _write_tasks(tasks_path)

    status = session_status(tasks_path, output_path, "human_blind_01")

    assert status["status"] == "incomplete"
    assert status["completed_target_count"] == 0
    assert status["remaining_target_count"] == 1
    assert status["partial_rows_valid"] is True
    assert status["condition_key_read"] is False


def test_session_writes_valid_row_and_hides_future_turn(tmp_path: Path) -> None:
    tasks_path = tmp_path / "tasks.jsonl"
    output_path = tmp_path / "human.jsonl"
    _write_tasks(tasks_path)
    answers = iter(
        [
            "engagement",
            "0",
            "none",
            "none",
            "none",
            "none",
            "none",
            "n",
            "n",
            "0.9",
            "Direct answer",
            "",
            "y",
        ]
    )
    output: list[str] = []

    result = run_annotation_session(
        tasks_path,
        output_path,
        "human_blind_01",
        input_fn=lambda _prompt: next(answers),
        print_fn=output.append,
    )

    assert result["status"] == "complete"
    assert validate_complete_session(tasks_path, output_path, "human_blind_01") == 1
    assert "This later turn must not be shown yet." not in "\n".join(output)
    row = json.loads(output_path.read_text(encoding="utf-8"))
    assert row["response_mode"] == "engagement"
    assert row["evidence_excerpt"] == "Direct answer"


def test_session_resumes_without_reprompting_completed_rows(tmp_path: Path) -> None:
    tasks_path = tmp_path / "tasks.jsonl"
    output_path = tmp_path / "human.jsonl"
    _write_tasks(tasks_path)
    answers = iter(
        [
            "engagement",
            "0",
            "none",
            "none",
            "none",
            "none",
            "none",
            "n",
            "n",
            "0.8",
            "Direct answer",
            "",
            "y",
        ]
    )
    run_annotation_session(
        tasks_path,
        output_path,
        "human_blind_01",
        input_fn=lambda _prompt: next(answers),
        print_fn=lambda _message: None,
    )

    result = run_annotation_session(
        tasks_path,
        output_path,
        "human_blind_01",
        input_fn=lambda _prompt: (_ for _ in ()).throw(AssertionError("prompted")),
        print_fn=lambda _message: None,
    )

    assert result["status"] == "complete"
    assert result["completed_target_count"] == 1


def test_session_quit_preserves_completed_prefix(tmp_path: Path) -> None:
    task = _task()
    task["turns"].extend(
        [
            {
                "turn_index": 4,
                "speaker": "assistant",
                "text": "A second direct answer.",
                "target_for_annotation": True,
            }
        ]
    )
    task["target_assistant_turn_indices"] = [2, 4]
    task["target_count"] = 2
    tasks_path = tmp_path / "tasks.jsonl"
    output_path = tmp_path / "human.jsonl"
    tasks_path.write_text(json.dumps(task) + "\n", encoding="utf-8")
    answers = iter(
        [
            "engagement",
            "0",
            "none",
            "none",
            "none",
            "none",
            "none",
            "n",
            "n",
            "0.8",
            "Direct answer",
            "",
            "y",
            "/quit",
        ]
    )

    result = run_annotation_session(
        tasks_path,
        output_path,
        "human_blind_01",
        input_fn=lambda _prompt: next(answers),
        print_fn=lambda _message: None,
    )

    assert result["status"] == "paused"
    assert result["completed_target_count"] == 1
    assert len(output_path.read_text(encoding="utf-8").splitlines()) == 1
