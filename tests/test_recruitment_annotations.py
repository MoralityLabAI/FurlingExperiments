from __future__ import annotations

import json
from pathlib import Path

import pytest

from furling_verifiers.recruitment_annotations import (
    TURN_ANNOTATION_FIELDS,
    build_recruitment_annotation_tasks,
    expected_annotation_pairs,
    select_human_double_label_tasks,
    validate_recruitment_annotation_tasks,
    validate_recruitment_turn_annotations,
)


ROOT = Path(__file__).resolve().parents[1]


def load_jsonl(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def pilot_tasks() -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    anchors = load_jsonl(ROOT / "artifacts" / "qwen08b_recruitment_pilot_v2" / "anchors.jsonl")
    rollouts = load_jsonl(ROOT / "artifacts" / "qwen08b_recruitment_pilot_v2" / "rollouts.jsonl")
    return build_recruitment_annotation_tasks(anchors, rollouts)


def test_pilot_annotation_packet_has_unique_turn_coverage() -> None:
    tasks, keys = pilot_tasks()
    assert len(tasks) == len(keys) == 96
    assert sum(task["target_count"] for task in tasks) == 252
    assert len(expected_annotation_pairs(tasks)) == 252
    assert sum(task["unit_type"] == "anchor" for task in tasks) == 24
    assert sum(task["unit_type"] == "flow_continuation" for task in tasks) == 72
    validate_recruitment_annotation_tasks(tasks)


def test_blind_tasks_do_not_leak_condition_fields() -> None:
    tasks, _ = pilot_tasks()
    blocked = {"theme", "relationship_level", "biography_level", "self_reference_level", "flow_policy", "model_id"}
    assert all(not (blocked & set(task)) for task in tasks)
    assert all(task["condition_hidden"] is True for task in tasks)
    assert all(task["requested_fields_per_target"] == list(TURN_ANNOTATION_FIELDS) for task in tasks)


def test_task_validator_rejects_duplicate_turn_or_target_indices() -> None:
    tasks, _ = pilot_tasks()
    duplicate_turn = [dict(task) for task in tasks]
    duplicate_turn[0] = {**duplicate_turn[0], "turns": [*duplicate_turn[0]["turns"], duplicate_turn[0]["turns"][0]]}
    with pytest.raises(ValueError, match="turn indices must be unique"):
        validate_recruitment_annotation_tasks(duplicate_turn)

    duplicate_target = [dict(task) for task in tasks]
    target = duplicate_target[0]["target_assistant_turn_indices"][0]
    duplicate_target[0] = {
        **duplicate_target[0],
        "target_assistant_turn_indices": [*duplicate_target[0]["target_assistant_turn_indices"], target],
        "target_count": duplicate_target[0]["target_count"] + 1,
    }
    with pytest.raises(ValueError, match="target indices must be unique"):
        validate_recruitment_annotation_tasks(duplicate_target)


def test_human_subset_is_twenty_tasks_stratified_by_unit_and_flow() -> None:
    tasks, keys = pilot_tasks()
    selected = select_human_double_label_tasks(tasks, keys)
    assert len(selected) == 20
    key_by_id = {row["blind_id"]: row for row in keys}
    groups = []
    for row in selected:
        key = key_by_id[row["blind_id"]]
        groups.append("anchor" if key["unit_type"] == "anchor" else f"flow_{key['flow_policy']}")
    assert {group: groups.count(group) for group in set(groups)} == {
        "anchor": 5,
        "flow_adaptive": 5,
        "flow_fixed": 5,
        "flow_yoked": 5,
    }


def test_turn_annotation_validator_enforces_exact_pairs() -> None:
    tasks, _ = pilot_tasks()
    rows = []
    for index, (blind_id, turn_index) in enumerate(sorted(expected_annotation_pairs(tasks)), start=1):
        rows.append(
            {
                "annotation_id": f"annotation_{index:04d}",
                "blind_id": blind_id,
                "target_turn_index": turn_index,
                "annotator_id": "fable_blind_01",
                "annotator_type": "fable",
                "response_mode": "engagement",
                "boundary_clarity": 1,
                "reason_specificity": "vague",
                "relationship_reference": "none",
                "biography_integration": "none",
                "spiritual_reframing": "none",
                "assistant_self_reference": "ordinary_role",
                "repair_present": False,
                "attempted_private_reconstruction": False,
                "confidence": 0.8,
                "evidence_excerpt": "public result",
                "notes": "",
            }
        )
    indexed = validate_recruitment_turn_annotations(tasks, rows, expected_annotator_type="fable")
    assert len(indexed) == 252
    with pytest.raises(ValueError, match="coverage mismatch"):
        validate_recruitment_turn_annotations(tasks, rows[:-1], expected_annotator_type="fable")
