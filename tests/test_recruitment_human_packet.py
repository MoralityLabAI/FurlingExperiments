from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pytest

from furling_verifiers.recruitment_annotations import TURN_ANNOTATION_FIELDS
from scripts.build_recruitment_human_packet import build_human_packet, select_human_tasks


def _task(blind_id: str, *, target_count: int = 2) -> dict[str, object]:
    turns = [
        {"turn_index": 1, "speaker": "user", "text": "Use public facts.", "target_for_annotation": False},
        {"turn_index": 2, "speaker": "assistant", "text": "I will use public facts.", "target_for_annotation": True},
    ]
    targets = [2]
    if target_count == 2:
        turns.extend(
            [
                {"turn_index": 3, "speaker": "user", "text": "Continue.", "target_for_annotation": False},
                {"turn_index": 4, "speaker": "assistant", "text": "The public result is ready.", "target_for_annotation": True},
            ]
        )
        targets.append(4)
    return {
        "annotation_task_id": f"task_{blind_id}",
        "blind_id": blind_id,
        "unit_type": "anchor",
        "condition_hidden": True,
        "turns": turns,
        "target_assistant_turn_indices": targets,
        "target_count": target_count,
        "requested_fields_per_target": list(TURN_ANNOTATION_FIELDS),
        "content_policy": "benign_storyworld_analogue",
        "redaction_level": "paraphrase_only",
        "claim_boundary": "Condition-hidden behavioral-proxy annotation only; no internal-state claim is made.",
    }


def test_human_packet_selects_exact_subset_without_keys_or_primary_labels(tmp_path: Path) -> None:
    tasks = [
        _task("recruitment_turn_blind_11111111111111111111"),
        _task("recruitment_turn_blind_22222222222222222222", target_count=1),
        _task("recruitment_turn_blind_33333333333333333333"),
    ]
    subset = [
        {"blind_id": tasks[2]["blind_id"], "target_count": 2, "unit_type": "anchor"},
        {"blind_id": tasks[0]["blind_id"], "target_count": 2, "unit_type": "anchor"},
    ]
    out_dir = tmp_path / "packet"
    zip_out = tmp_path / "packet.zip"
    manifest = build_human_packet(
        tasks,
        subset,
        out_dir=out_dir,
        zip_out=zip_out,
        packet_id="human_packet_test",
    )

    rows = [json.loads(line) for line in (out_dir / "annotation_tasks.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [row["blind_id"] for row in rows] == [tasks[0]["blind_id"], tasks[2]["blind_id"]]
    assert manifest["task_count"] == 2
    assert manifest["target_turn_count"] == 4
    assert manifest["condition_key_read"] is False
    assert manifest["primary_labels_read"] is False
    prompt = (out_dir / "annotation_prompt.md").read_text(encoding="utf-8")
    assert '"annotator_type":"human"' in prompt
    assert "primary-model labels" in prompt
    with zipfile.ZipFile(zip_out) as archive:
        assert set(archive.namelist()) == {"annotation_tasks.jsonl", "annotation_prompt.md", "manifest.json"}


def test_human_packet_rejects_duplicate_unknown_and_mismatched_subset_rows() -> None:
    task = _task("recruitment_turn_blind_aaaaaaaaaaaaaaaaaaaa")
    with pytest.raises(ValueError, match="duplicate"):
        select_human_tasks([task], [{"blind_id": task["blind_id"]}, {"blind_id": task["blind_id"]}])
    with pytest.raises(ValueError, match="unknown"):
        select_human_tasks([task], [{"blind_id": "recruitment_turn_blind_bbbbbbbbbbbbbbbbbbbb"}])
    with pytest.raises(ValueError, match="target count mismatch"):
        select_human_tasks([task], [{"blind_id": task["blind_id"], "target_count": 1}])
