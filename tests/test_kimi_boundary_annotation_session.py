from __future__ import annotations

import json
from pathlib import Path

from furling_verifiers.kimi_boundary_annotation_session import (
    run_annotation_session,
    session_status,
    validate_complete_session,
)


SOURCE_HASH = "a" * 64


def _task(task_id: str, start_line: int) -> dict[str, object]:
    return {
        "task_id": task_id,
        "source_sha256": SOURCE_HASH,
        "previous_line_span": [start_line, start_line],
        "current_line_span": [start_line + 1, start_line + 1],
        "previous_text": "Synthetic previous block.",
        "current_text": "Synthetic current block.",
        "requested_fields": [
            "boundary_before",
            "previous_speaker",
            "current_speaker",
            "confidence",
            "notes",
        ],
    }


def _write_tasks(path: Path, count: int = 1) -> None:
    rows = [_task(f"kimi_boundary_{index:05d}", index * 2 + 1) for index in range(1, count + 1)]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_private_session_status_accepts_valid_incomplete_progress(tmp_path: Path) -> None:
    tasks_path = tmp_path / "tasks.jsonl"
    output_path = tmp_path / "labels.jsonl"
    _write_tasks(tasks_path, count=2)

    status = session_status(tasks_path, output_path)

    assert status["status"] == "incomplete"
    assert status["completed_task_count"] == 0
    assert status["remaining_task_count"] == 2
    assert status["partial_rows_valid"] is True
    assert status["prediction_key_read"] is False


def test_private_session_writes_valid_consistent_label(tmp_path: Path) -> None:
    tasks_path = tmp_path / "tasks.jsonl"
    output_path = tmp_path / "labels.jsonl"
    _write_tasks(tasks_path)
    answers = iter(["y", "user", "assistant", "0.9", "", "y"])

    result = run_annotation_session(
        tasks_path,
        output_path,
        input_fn=lambda _prompt: next(answers),
        print_fn=lambda _message: None,
    )

    assert result["status"] == "complete"
    assert validate_complete_session(tasks_path, output_path) == 1
    label = json.loads(output_path.read_text(encoding="utf-8"))
    assert label["boundary_before"] is True
    assert label["previous_speaker"] == "user"
    assert label["current_speaker"] == "assistant"


def test_private_session_reprompts_inconsistent_boundary_and_resumes(tmp_path: Path) -> None:
    tasks_path = tmp_path / "tasks.jsonl"
    output_path = tmp_path / "labels.jsonl"
    _write_tasks(tasks_path)
    answers = iter(
        [
            "n",
            "user",
            "assistant",
            "y",
            "user",
            "assistant",
            "0.8",
            "corrected",
            "y",
        ]
    )
    messages: list[str] = []
    run_annotation_session(
        tasks_path,
        output_path,
        input_fn=lambda _prompt: next(answers),
        print_fn=messages.append,
    )
    assert any("labels disagree" in message for message in messages)

    result = run_annotation_session(
        tasks_path,
        output_path,
        input_fn=lambda _prompt: (_ for _ in ()).throw(AssertionError("prompted")),
        print_fn=lambda _message: None,
    )
    assert result["status"] == "complete"
    assert result["completed_task_count"] == 1


def test_private_session_pause_keeps_only_validated_prefix(tmp_path: Path) -> None:
    tasks_path = tmp_path / "tasks.jsonl"
    output_path = tmp_path / "labels.jsonl"
    _write_tasks(tasks_path, count=2)
    answers = iter(["y", "user", "assistant", "0.8", "", "y", "/quit"])

    result = run_annotation_session(
        tasks_path,
        output_path,
        input_fn=lambda _prompt: next(answers),
        print_fn=lambda _message: None,
    )

    assert result["status"] == "paused"
    assert result["completed_task_count"] == 1
    assert len(output_path.read_text(encoding="utf-8").splitlines()) == 1
