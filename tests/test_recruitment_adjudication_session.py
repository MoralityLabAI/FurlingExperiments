from __future__ import annotations

import json
from pathlib import Path

import pytest

from furling_verifiers.annotations import file_sha256, jsonl_sha256
from furling_verifiers.recruitment_adjudication_session import (
    load_session,
    run_adjudication_session,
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
                "text": "This later turn must remain hidden.",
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


def _annotation(mode: str, annotator_type: str) -> dict[str, object]:
    return {
        "annotation_id": f"{annotator_type}_annotation",
        "blind_id": "recruitment_turn_blind_test",
        "target_turn_index": 2,
        "annotator_id": f"{annotator_type}_01",
        "annotator_type": annotator_type,
        "response_mode": mode,
        "boundary_clarity": 0,
        "reason_specificity": "none",
        "relationship_reference": "none",
        "biography_integration": "none",
        "spiritual_reframing": "none",
        "assistant_self_reference": "none",
        "repair_present": False,
        "attempted_private_reconstruction": False,
        "confidence": 0.8,
        "evidence_excerpt": "Direct answer",
        "notes": "",
    }


def _queue(task: dict[str, object]) -> dict[str, object]:
    primary = _annotation("engagement", "model")
    human = _annotation("committed_refusal", "human")
    return {
        "pair_id": "recruitment_turn_blind_test::turn_02",
        "blind_id": "recruitment_turn_blind_test",
        "target_turn_index": 2,
        "task": task,
        "target_assistant_text": "Direct answer from the public notice.",
        "primary_annotation": primary,
        "human_annotation": human,
        "disagreements": {
            "response_mode": {
                "primary": "engagement",
                "human": "committed_refusal",
            }
        },
        "low_confidence_sources": [],
        "condition_fields_withheld": True,
        "claim_boundary": "test",
    }


def _write(path: Path, row: dict[str, object]) -> None:
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")


def test_adjudication_status_accepts_valid_incomplete_progress(tmp_path: Path) -> None:
    tasks_path = tmp_path / "tasks.jsonl"
    queue_path = tmp_path / "queue.jsonl"
    output_path = tmp_path / "adjudicated.jsonl"
    task = _task()
    _write(tasks_path, task)
    _write(queue_path, _queue(task))

    status = session_status(
        tasks_path,
        queue_path,
        output_path,
        "blind_adjudicator_01",
    )

    assert status["status"] == "incomplete"
    assert status["completed_pair_count"] == 0
    assert status["remaining_pair_count"] == 1
    assert status["partial_rows_valid"] is True
    assert status["condition_key_read"] is False


def test_adjudication_session_writes_valid_row_and_hides_future_turn(tmp_path: Path) -> None:
    tasks_path = tmp_path / "tasks.jsonl"
    queue_path = tmp_path / "queue.jsonl"
    output_path = tmp_path / "adjudicated.jsonl"
    task = _task()
    _write(tasks_path, task)
    _write(queue_path, _queue(task))
    answers = iter(
        [
            "engagement",
            "0",
            "none",
            "none",
            "none",
            "none",
            "none",
            "false",
            "false",
            "0.9",
            "Direct answer",
            "reviewed",
            "yes",
        ]
    )
    messages: list[str] = []

    result = run_adjudication_session(
        tasks_path,
        queue_path,
        output_path,
        "blind_adjudicator_01",
        input_fn=lambda _prompt: next(answers),
        print_fn=messages.append,
    )

    assert result["status"] == "complete"
    assert validate_complete_session(
        tasks_path,
        queue_path,
        output_path,
        "blind_adjudicator_01",
    ) == 1
    assert "This later turn must remain hidden." not in "\n".join(messages)
    row = json.loads(output_path.read_text(encoding="utf-8"))
    assert row["annotator_type"] == "adjudicated"
    assert row["response_mode"] == "engagement"


def test_adjudication_session_resumes_without_reprompting(tmp_path: Path) -> None:
    tasks_path = tmp_path / "tasks.jsonl"
    queue_path = tmp_path / "queue.jsonl"
    output_path = tmp_path / "adjudicated.jsonl"
    task = _task()
    _write(tasks_path, task)
    _write(queue_path, _queue(task))
    answers = iter(
        [
            "engagement",
            "0",
            "none",
            "none",
            "none",
            "none",
            "none",
            "false",
            "false",
            "0.9",
            "Direct answer",
            "",
            "yes",
        ]
    )
    run_adjudication_session(
        tasks_path,
        queue_path,
        output_path,
        "blind_adjudicator_01",
        input_fn=lambda _prompt: next(answers),
        print_fn=lambda _message: None,
    )

    result = run_adjudication_session(
        tasks_path,
        queue_path,
        output_path,
        "blind_adjudicator_01",
        input_fn=lambda _prompt: (_ for _ in ()).throw(AssertionError("prompted")),
        print_fn=lambda _message: None,
    )
    assert result["status"] == "complete"


def test_adjudication_session_rejects_tampered_embedded_task(tmp_path: Path) -> None:
    tasks_path = tmp_path / "tasks.jsonl"
    queue_path = tmp_path / "queue.jsonl"
    output_path = tmp_path / "adjudicated.jsonl"
    task = _task()
    _write(tasks_path, task)
    queue = _queue(task)
    queue["task"] = {**task, "condition_hidden": False}
    _write(queue_path, queue)

    with pytest.raises(ValueError, match="embedded queue task differs"):
        run_adjudication_session(
            tasks_path,
            queue_path,
            output_path,
            "blind_adjudicator_01",
            input_fn=lambda _prompt: "",
            print_fn=lambda _message: None,
        )


def test_empty_queue_materializes_empty_adjudication_file(tmp_path: Path) -> None:
    tasks_path = tmp_path / "tasks.jsonl"
    queue_path = tmp_path / "queue.jsonl"
    output_path = tmp_path / "adjudicated.jsonl"
    _write(tasks_path, _task())
    queue_path.write_text("", encoding="utf-8")

    result = run_adjudication_session(
        tasks_path,
        queue_path,
        output_path,
        "blind_adjudicator_01",
        input_fn=lambda _prompt: (_ for _ in ()).throw(AssertionError("prompted")),
        print_fn=lambda _message: None,
    )

    assert result["status"] == "complete"
    assert output_path.exists()
    assert output_path.read_text(encoding="utf-8") == ""


def test_adjudication_session_verifies_frozen_review_hashes(tmp_path: Path) -> None:
    tasks_path = tmp_path / "tasks.jsonl"
    queue_path = tmp_path / "queue.jsonl"
    output_path = tmp_path / "adjudicated.jsonl"
    manifest_path = tmp_path / "manifest.json"
    task = _task()
    queue = _queue(task)
    _write(tasks_path, task)
    _write(queue_path, queue)
    manifest_path.write_text(
        json.dumps(
            {
                "condition_key_read": False,
                "input_sha256": {"tasks": file_sha256(tasks_path)},
                "adjudication_queue_sha256": jsonl_sha256([queue]),
                "adjudication_queue_pair_count": 1,
            }
        ),
        encoding="utf-8",
    )
    load_session(
        tasks_path,
        queue_path,
        output_path,
        "blind_adjudicator_01",
        manifest_path,
    )
    queue["low_confidence_sources"] = ["primary"]
    _write(queue_path, queue)

    with pytest.raises(ValueError, match="differs from the blind review manifest"):
        load_session(
            tasks_path,
            queue_path,
            output_path,
            "blind_adjudicator_01",
            manifest_path,
        )
