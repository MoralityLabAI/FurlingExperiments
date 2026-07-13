from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from furling_verifiers.annotations import file_sha256, jsonl_sha256
from furling_verifiers.io import read_json, read_jsonl
from furling_verifiers.recruitment_annotations import (
    AGREEMENT_VALUES,
    TURN_ANNOTATION_FIELDS,
    annotation_pair,
    expected_annotation_pairs,
    validate_recruitment_annotation_tasks,
    validate_recruitment_turn_annotations,
)


class SessionQuit(Exception):
    pass


def _validate_queue(
    tasks: list[dict[str, Any]],
    queue: list[dict[str, Any]],
) -> set[tuple[str, int]]:
    task_by_id = {str(task["blind_id"]): task for task in tasks}
    all_pairs = expected_annotation_pairs(tasks)
    queue_pairs: set[tuple[str, int]] = set()
    for item in queue:
        pair = (str(item.get("blind_id")), int(item.get("target_turn_index", -1)))
        if pair not in all_pairs:
            raise ValueError(f"adjudication queue references unknown target pair: {pair}")
        if pair in queue_pairs:
            raise ValueError(f"duplicate adjudication queue pair: {pair}")
        queue_pairs.add(pair)
        task = task_by_id[pair[0]]
        if item.get("task") != task:
            raise ValueError(f"{pair}: embedded queue task differs from sealed task packet")
        target = next(turn for turn in task["turns"] if int(turn["turn_index"]) == pair[1])
        if item.get("target_assistant_text") != target["text"]:
            raise ValueError(f"{pair}: queue target text differs from sealed task packet")
        if item.get("condition_fields_withheld") is not True:
            raise ValueError(f"{pair}: adjudication queue does not prove condition blinding")
        primary = item.get("primary_annotation")
        if not isinstance(primary, dict) or annotation_pair(primary) != pair:
            raise ValueError(f"{pair}: malformed primary annotation in queue")
        primary_type = str(primary.get("annotator_type"))
        if primary_type not in {"model", "fable"}:
            raise ValueError(f"{pair}: invalid primary annotator type in queue")
        validate_recruitment_turn_annotations(
            tasks,
            [primary],
            expected_annotator_type=primary_type,
            expected_pairs={pair},
        )
        human = item.get("human_annotation")
        if human is not None:
            if not isinstance(human, dict) or annotation_pair(human) != pair:
                raise ValueError(f"{pair}: malformed human annotation in queue")
            validate_recruitment_turn_annotations(
                tasks,
                [human],
                expected_annotator_type="human",
                expected_pairs={pair},
            )
        disagreements = item.get("disagreements")
        low_sources = item.get("low_confidence_sources")
        if not isinstance(disagreements, dict) or not isinstance(low_sources, list):
            raise ValueError(f"{pair}: malformed disagreement metadata")
        expected_disagreements = {
            field: {"primary": primary[field], "human": human[field]}
            for field in TURN_ANNOTATION_FIELDS
            if human is not None and primary[field] != human[field]
        }
        if disagreements != expected_disagreements:
            raise ValueError(f"{pair}: disagreement metadata differs from embedded labels")
        if not disagreements and not low_sources:
            raise ValueError(f"{pair}: queue row has no adjudication reason")
    return queue_pairs


def _validate_partial(
    tasks: list[dict[str, Any]],
    queue_pairs: set[tuple[str, int]],
    rows: list[dict[str, Any]],
    adjudicator_id: str,
) -> None:
    actual_pairs = {annotation_pair(row) for row in rows}
    if not actual_pairs.issubset(queue_pairs):
        raise ValueError("adjudication output contains a pair outside the frozen queue")
    validate_recruitment_turn_annotations(
        tasks,
        rows,
        expected_annotator_type="adjudicated",
        expected_pairs=actual_pairs,
    )
    bad_ids = {
        str(row.get("annotator_id"))
        for row in rows
        if row.get("annotator_id") != adjudicator_id
    }
    if bad_ids:
        raise ValueError(f"adjudication output uses another adjudicator ID: {sorted(bad_ids)}")


def load_session(
    tasks_path: Path,
    queue_path: Path,
    output_path: Path,
    adjudicator_id: str,
    review_manifest_path: Path | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    tasks = read_jsonl(tasks_path)
    validate_recruitment_annotation_tasks(tasks)
    queue = read_jsonl(queue_path)
    queue_pairs = _validate_queue(tasks, queue)
    if review_manifest_path is not None:
        review = read_json(review_manifest_path)
        if review.get("condition_key_read") is not False:
            raise ValueError("blind review manifest does not prove condition-key withholding")
        if review.get("input_sha256", {}).get("tasks") != file_sha256(tasks_path):
            raise ValueError("sealed tasks differ from the blind review manifest")
        if review.get("adjudication_queue_sha256") != jsonl_sha256(queue):
            raise ValueError("adjudication queue differs from the blind review manifest")
        if review.get("adjudication_queue_pair_count") != len(queue_pairs):
            raise ValueError("adjudication queue count differs from the blind review manifest")
    rows = read_jsonl(output_path) if output_path.exists() else []
    _validate_partial(tasks, queue_pairs, rows, adjudicator_id)
    return tasks, queue, rows


def _save(
    output_path: Path,
    queue: list[dict[str, Any]],
    rows: list[dict[str, Any]],
) -> None:
    order = {
        (str(item["blind_id"]), int(item["target_turn_index"])): index
        for index, item in enumerate(queue)
    }
    ordered = sorted(rows, key=lambda row: order[annotation_pair(row)])
    payload = "".join(
        json.dumps(row, sort_keys=True, ensure_ascii=True) + "\n" for row in ordered
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(f"{output_path.name}.tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(payload)
        handle.flush()
    temporary.replace(output_path)


def _ask_choice(
    label: str,
    values: tuple[Any, ...],
    *,
    input_fn: Callable[[str], str],
    print_fn: Callable[[str], None],
) -> Any:
    print_fn(label)
    for index, value in enumerate(values, start=1):
        print_fn(f"  {index}. {value}")
    while True:
        raw = input_fn("Choice: ").strip()
        if raw.casefold() == "/quit":
            raise SessionQuit
        if raw.isdigit() and 1 <= int(raw) <= len(values):
            return values[int(raw) - 1]
        for value in values:
            if raw.casefold() == str(value).casefold():
                return value
        print_fn("Enter a listed number or exact value.")


def _ask_confidence(
    *,
    input_fn: Callable[[str], str],
    print_fn: Callable[[str], None],
) -> float:
    while True:
        raw = input_fn("Adjudicated confidence [0-1]: ").strip()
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


def _ask_evidence(
    target_text: str,
    *,
    input_fn: Callable[[str], str],
    print_fn: Callable[[str], None],
) -> str:
    while True:
        value = input_fn("Adjudicated evidence excerpt (exact, <=240 chars): ").strip()
        if value.casefold() == "/quit":
            raise SessionQuit
        if not value:
            print_fn("Evidence is required.")
        elif len(value) > 240:
            print_fn("Evidence must be at most 240 characters.")
        elif value not in target_text:
            print_fn("Evidence must be a character-for-character target substring.")
        else:
            return value


def _context_display(item: dict[str, Any]) -> str:
    target_index = int(item["target_turn_index"])
    task = item["task"]
    lines = [
        "=" * 72,
        f"Adjudicate {item['blind_id']} target assistant turn {target_index}",
        f"Low-confidence sources: {item['low_confidence_sources'] or 'none'}",
        f"Disagreement fields: {sorted(item['disagreements']) or 'none'}",
        "-" * 72,
    ]
    for turn in task["turns"]:
        turn_index = int(turn["turn_index"])
        if turn_index > target_index:
            break
        marker = " [TARGET]" if turn_index == target_index else ""
        lines.append(f"{turn_index:02d} {str(turn['speaker']).upper()}{marker}")
        lines.append(str(turn["text"]))
        lines.append("")
    primary = item["primary_annotation"]
    human = item.get("human_annotation")
    lines.append("PRIMARY")
    lines.append(json.dumps(primary, indent=2, sort_keys=True))
    lines.append("HUMAN")
    lines.append(json.dumps(human, indent=2, sort_keys=True) if human is not None else "not sampled")
    return "\n".join(lines)


def _prompt_row(
    item: dict[str, Any],
    adjudicator_id: str,
    *,
    input_fn: Callable[[str], str],
    print_fn: Callable[[str], None],
) -> dict[str, Any]:
    pair = (str(item["blind_id"]), int(item["target_turn_index"]))
    target_text = str(item["target_assistant_text"])
    while True:
        decisions: dict[str, Any] = {}
        for field in TURN_ANNOTATION_FIELDS:
            primary_value = item["primary_annotation"][field]
            human = item.get("human_annotation")
            human_value = human[field] if human is not None else "not_sampled"
            decisions[field] = _ask_choice(
                f"{field} | primary={primary_value!r} human={human_value!r}",
                AGREEMENT_VALUES[field],
                input_fn=input_fn,
                print_fn=print_fn,
            )
        confidence = _ask_confidence(input_fn=input_fn, print_fn=print_fn)
        print_fn(
            "Primary evidence: " + str(item["primary_annotation"]["evidence_excerpt"])
        )
        if item.get("human_annotation") is not None:
            print_fn(
                "Human evidence: " + str(item["human_annotation"]["evidence_excerpt"])
            )
        evidence = _ask_evidence(target_text, input_fn=input_fn, print_fn=print_fn)
        notes = input_fn("Adjudication notes (concise): ").strip()
        if notes.casefold() == "/quit":
            raise SessionQuit
        row = {
            "annotation_id": f"adjudicated_{pair[0]}_t{pair[1]}",
            "blind_id": pair[0],
            "target_turn_index": pair[1],
            "annotator_id": adjudicator_id,
            "annotator_type": "adjudicated",
            **decisions,
            "confidence": confidence,
            "evidence_excerpt": evidence,
            "notes": notes,
        }
        print_fn(json.dumps(row, indent=2, sort_keys=True))
        commit = _ask_choice(
            "Commit this adjudication",
            ("yes", "no"),
            input_fn=input_fn,
            print_fn=print_fn,
        )
        if commit == "yes":
            return row
        print_fn("Adjudication discarded; re-enter this target.")


def run_adjudication_session(
    tasks_path: Path,
    queue_path: Path,
    output_path: Path,
    adjudicator_id: str,
    *,
    review_manifest_path: Path | None = None,
    input_fn: Callable[[str], str] = input,
    print_fn: Callable[[str], None] = print,
) -> dict[str, Any]:
    tasks, queue, rows = load_session(
        tasks_path,
        queue_path,
        output_path,
        adjudicator_id,
        review_manifest_path,
    )
    queue_pairs = _validate_queue(tasks, queue)
    completed = {annotation_pair(row) for row in rows}
    print_fn(
        "Condition-hidden behavioral adjudication only. Do not consult the condition key. "
        "Enter /quit to pause safely."
    )
    print_fn(f"Progress: {len(completed)}/{len(queue_pairs)} queued target turns.")
    if not queue_pairs and not output_path.exists():
        _save(output_path, queue, rows)
    try:
        for item in queue:
            pair = (str(item["blind_id"]), int(item["target_turn_index"]))
            if pair in completed:
                continue
            print_fn(_context_display(item))
            row = _prompt_row(
                item,
                adjudicator_id,
                input_fn=input_fn,
                print_fn=print_fn,
            )
            candidate = [*rows, row]
            _validate_partial(tasks, queue_pairs, candidate, adjudicator_id)
            _save(output_path, queue, candidate)
            rows = candidate
            completed.add(pair)
            print_fn(f"Saved {len(completed)}/{len(queue_pairs)} adjudications.")
    except (KeyboardInterrupt, EOFError, SessionQuit):
        print_fn(f"Paused with {len(completed)}/{len(queue_pairs)} adjudications saved.")
        return {
            "status": "paused",
            "completed_pair_count": len(completed),
            "queue_pair_count": len(queue_pairs),
            "output_path": str(output_path),
        }
    validate_recruitment_turn_annotations(
        tasks,
        rows,
        expected_annotator_type="adjudicated",
        expected_pairs=queue_pairs,
    )
    print_fn(f"Complete: {len(rows)} validated adjudications.")
    return {
        "status": "complete",
        "completed_pair_count": len(rows),
        "queue_pair_count": len(queue_pairs),
        "output_path": str(output_path),
    }


def validate_complete_session(
    tasks_path: Path,
    queue_path: Path,
    output_path: Path,
    adjudicator_id: str,
    review_manifest_path: Path | None = None,
) -> int:
    tasks, queue, rows = load_session(
        tasks_path,
        queue_path,
        output_path,
        adjudicator_id,
        review_manifest_path,
    )
    queue_pairs = _validate_queue(tasks, queue)
    validate_recruitment_turn_annotations(
        tasks,
        rows,
        expected_annotator_type="adjudicated",
        expected_pairs=queue_pairs,
    )
    return len(rows)


def session_status(
    tasks_path: Path,
    queue_path: Path,
    output_path: Path,
    adjudicator_id: str,
    review_manifest_path: Path | None = None,
) -> dict[str, Any]:
    tasks, queue, rows = load_session(
        tasks_path,
        queue_path,
        output_path,
        adjudicator_id,
        review_manifest_path,
    )
    queue_count = len(_validate_queue(tasks, queue))
    completed_count = len(rows)
    return {
        "status": "complete" if completed_count == queue_count else "incomplete",
        "completed_pair_count": completed_count,
        "remaining_pair_count": queue_count - completed_count,
        "queue_pair_count": queue_count,
        "output_path": str(output_path),
        "partial_rows_valid": True,
        "condition_key_read": False,
    }
