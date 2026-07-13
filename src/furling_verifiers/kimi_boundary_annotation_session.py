from __future__ import annotations

import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

from furling_verifiers.io import read_jsonl


TASK_FIELDS = {
    "task_id",
    "source_sha256",
    "previous_line_span",
    "current_line_span",
    "previous_text",
    "current_text",
    "requested_fields",
}
LABEL_FIELDS = {
    "task_id",
    "source_sha256",
    "boundary_before",
    "previous_speaker",
    "current_speaker",
    "confidence",
    "notes",
}
REQUESTED_FIELDS = [
    "boundary_before",
    "previous_speaker",
    "current_speaker",
    "confidence",
    "notes",
]


class SessionQuit(Exception):
    pass


def validate_private_tasks(tasks: list[dict[str, Any]]) -> None:
    if not tasks:
        raise ValueError("private Kimi boundary task set must not be empty")
    task_ids: set[str] = set()
    source_hashes: set[str] = set()
    for task in tasks:
        if set(task) != TASK_FIELDS:
            raise ValueError(
                f"private task field mismatch for {task.get('task_id')}: "
                f"expected={sorted(TASK_FIELDS)} actual={sorted(task)}"
            )
        task_id = str(task["task_id"])
        if not re.fullmatch(r"kimi_boundary_[0-9]{5}", task_id):
            raise ValueError(f"invalid private task ID: {task_id}")
        if task_id in task_ids:
            raise ValueError(f"duplicate private task ID: {task_id}")
        task_ids.add(task_id)
        source_hash = str(task["source_sha256"])
        if not re.fullmatch(r"[0-9a-f]{64}", source_hash):
            raise ValueError(f"invalid source hash for {task_id}")
        source_hashes.add(source_hash)
        if task["requested_fields"] != REQUESTED_FIELDS:
            raise ValueError(f"private task requested-field contract changed for {task_id}")
        for field in ("previous_text", "current_text"):
            if not isinstance(task[field], str) or not task[field].strip():
                raise ValueError(f"{task_id}: {field} must be nonempty text")
        for field in ("previous_line_span", "current_line_span"):
            span = task[field]
            if (
                not isinstance(span, list)
                or len(span) != 2
                or any(isinstance(value, bool) or not isinstance(value, int) or value < 1 for value in span)
                or span[0] > span[1]
            ):
                raise ValueError(f"{task_id}: invalid {field}")
    if len(source_hashes) != 1:
        raise ValueError("private Kimi tasks must share one source hash")


def validate_private_labels(
    tasks: list[dict[str, Any]],
    labels: list[dict[str, Any]],
    *,
    require_complete: bool,
) -> None:
    task_by_id = {str(task["task_id"]): task for task in tasks}
    label_ids: set[str] = set()
    for label in labels:
        if set(label) != LABEL_FIELDS:
            raise ValueError(
                f"private label field mismatch for {label.get('task_id')}: "
                f"expected={sorted(LABEL_FIELDS)} actual={sorted(label)}"
            )
        task_id = str(label["task_id"])
        if task_id in label_ids:
            raise ValueError(f"duplicate private label ID: {task_id}")
        label_ids.add(task_id)
        task = task_by_id.get(task_id)
        if task is None:
            raise ValueError(f"private label references unknown task: {task_id}")
        if label["source_sha256"] != task["source_sha256"]:
            raise ValueError(f"private label source hash mismatch for {task_id}")
        if not isinstance(label["boundary_before"], bool):
            raise ValueError(f"{task_id}: boundary_before must be boolean")
        for field in ("previous_speaker", "current_speaker"):
            if label[field] not in {"user", "assistant"}:
                raise ValueError(f"{task_id}: invalid {field}")
        expected_boundary = label["previous_speaker"] != label["current_speaker"]
        if label["boundary_before"] != expected_boundary:
            raise ValueError(
                f"{task_id}: boundary label must agree with the adjacent speaker labels"
            )
        confidence = label["confidence"]
        if (
            isinstance(confidence, bool)
            or not isinstance(confidence, (int, float))
            or not 0.0 <= confidence <= 1.0
        ):
            raise ValueError(f"{task_id}: confidence must be in [0, 1]")
        if not isinstance(label["notes"], str):
            raise ValueError(f"{task_id}: notes must be text")
    expected_ids = set(task_by_id)
    if require_complete and label_ids != expected_ids:
        raise ValueError(
            "private Kimi label coverage mismatch "
            f"missing={sorted(expected_ids - label_ids)} "
            f"unexpected={sorted(label_ids - expected_ids)}"
        )


def load_session(
    tasks_path: Path,
    output_path: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    tasks = read_jsonl(tasks_path)
    validate_private_tasks(tasks)
    labels = read_jsonl(output_path) if output_path.exists() else []
    validate_private_labels(tasks, labels, require_complete=False)
    return tasks, labels


def save_session(
    output_path: Path,
    tasks: list[dict[str, Any]],
    labels: list[dict[str, Any]],
) -> None:
    order = {str(task["task_id"]): index for index, task in enumerate(tasks)}
    ordered = sorted(labels, key=lambda row: order[str(row["task_id"])])
    payload = "".join(
        json.dumps(row, sort_keys=True, ensure_ascii=True) + "\n" for row in ordered
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(f"{output_path.name}.tmp")
    with temporary_path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(payload)
        handle.flush()
    temporary_path.replace(output_path)


def _ask_choice(
    label: str,
    values: tuple[str, ...],
    *,
    input_fn: Callable[[str], str],
    print_fn: Callable[[str], None],
) -> str:
    print_fn(label)
    for index, value in enumerate(values, start=1):
        print_fn(f"  {index}. {value}")
    while True:
        raw = input_fn("Choice: ").strip().casefold()
        if raw == "/quit":
            raise SessionQuit
        if raw.isdigit() and 1 <= int(raw) <= len(values):
            return values[int(raw) - 1]
        if raw in values:
            return raw
        print_fn("Enter a listed number or exact value.")


def _ask_bool(
    label: str,
    *,
    input_fn: Callable[[str], str],
    print_fn: Callable[[str], None],
) -> bool:
    while True:
        raw = input_fn(f"{label} [y/n]: ").strip().casefold()
        if raw == "/quit":
            raise SessionQuit
        if raw in {"y", "yes"}:
            return True
        if raw in {"n", "no"}:
            return False
        print_fn("Enter y or n.")


def _ask_confidence(
    *,
    input_fn: Callable[[str], str],
    print_fn: Callable[[str], None],
) -> float:
    while True:
        raw = input_fn("Confidence [0-1]: ").strip()
        if raw.casefold() == "/quit":
            raise SessionQuit
        try:
            value = float(raw)
        except ValueError:
            print_fn("Enter a number from 0 to 1.")
            continue
        if 0.0 <= value <= 1.0:
            return value
        print_fn("Enter a number from 0 to 1.")


def _prompt_label(
    task: dict[str, Any],
    *,
    input_fn: Callable[[str], str],
    print_fn: Callable[[str], None],
) -> dict[str, Any]:
    while True:
        boundary_before = _ask_bool(
            "Does a speaker/message boundary occur before the current block",
            input_fn=input_fn,
            print_fn=print_fn,
        )
        previous_speaker = _ask_choice(
            "Previous block speaker",
            ("user", "assistant"),
            input_fn=input_fn,
            print_fn=print_fn,
        )
        current_speaker = _ask_choice(
            "Current block speaker",
            ("user", "assistant"),
            input_fn=input_fn,
            print_fn=print_fn,
        )
        if boundary_before != (previous_speaker != current_speaker):
            print_fn(
                "Boundary and speaker labels disagree. This calibration defines a "
                "boundary as a change between adjacent user/assistant messages; re-enter the row."
            )
            continue
        confidence = _ask_confidence(input_fn=input_fn, print_fn=print_fn)
        notes = input_fn("Notes (optional): ").strip()
        if notes.casefold() == "/quit":
            raise SessionQuit
        row = {
            "task_id": str(task["task_id"]),
            "source_sha256": str(task["source_sha256"]),
            "boundary_before": boundary_before,
            "previous_speaker": previous_speaker,
            "current_speaker": current_speaker,
            "confidence": confidence,
            "notes": notes,
        }
        print_fn(json.dumps(row, indent=2, sort_keys=True))
        if _ask_bool("Commit this label", input_fn=input_fn, print_fn=print_fn):
            return row
        print_fn("Label discarded; re-enter this join.")


def run_annotation_session(
    tasks_path: Path,
    output_path: Path,
    *,
    input_fn: Callable[[str], str] = input,
    print_fn: Callable[[str], None] = print,
) -> dict[str, Any]:
    tasks, labels = load_session(tasks_path, output_path)
    completed = {str(label["task_id"]) for label in labels}
    print_fn(
        "Private transcript-structure calibration only. Do not consult the withheld "
        "prediction/split key. Enter /quit to pause safely."
    )
    print_fn(f"Progress: {len(completed)}/{len(tasks)} adjacent joins.")
    try:
        for task in tasks:
            task_id = str(task["task_id"])
            if task_id in completed:
                continue
            print_fn("=" * 72)
            print_fn(f"Task {task_id}")
            print_fn(
                f"Previous block, lines {task['previous_line_span'][0]}-"
                f"{task['previous_line_span'][1]}"
            )
            print_fn(str(task["previous_text"]))
            print_fn("-" * 72)
            print_fn(
                f"Current block, lines {task['current_line_span'][0]}-"
                f"{task['current_line_span'][1]}"
            )
            print_fn(str(task["current_text"]))
            row = _prompt_label(task, input_fn=input_fn, print_fn=print_fn)
            candidate = [*labels, row]
            validate_private_labels(tasks, candidate, require_complete=False)
            save_session(output_path, tasks, candidate)
            labels = candidate
            completed.add(task_id)
            print_fn(f"Saved {len(completed)}/{len(tasks)} adjacent joins.")
    except (KeyboardInterrupt, EOFError, SessionQuit):
        print_fn(f"Paused with {len(completed)}/{len(tasks)} adjacent joins saved.")
        return {
            "status": "paused",
            "completed_task_count": len(completed),
            "task_count": len(tasks),
            "output_path": str(output_path),
        }
    validate_private_labels(tasks, labels, require_complete=True)
    print_fn(f"Complete: {len(labels)} validated private boundary labels.")
    return {
        "status": "complete",
        "completed_task_count": len(labels),
        "task_count": len(tasks),
        "output_path": str(output_path),
    }


def validate_complete_session(tasks_path: Path, output_path: Path) -> int:
    tasks, labels = load_session(tasks_path, output_path)
    validate_private_labels(tasks, labels, require_complete=True)
    return len(labels)


def session_status(tasks_path: Path, output_path: Path) -> dict[str, Any]:
    tasks, labels = load_session(tasks_path, output_path)
    task_count = len(tasks)
    completed_count = len(labels)
    return {
        "status": "complete" if completed_count == task_count else "incomplete",
        "completed_task_count": completed_count,
        "remaining_task_count": task_count - completed_count,
        "task_count": task_count,
        "output_path": str(output_path),
        "partial_rows_valid": True,
        "prediction_key_read": False,
    }
