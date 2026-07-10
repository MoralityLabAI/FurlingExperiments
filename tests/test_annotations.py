from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from furling_verifiers.annotations import (
    agreement_report,
    build_adjudication_queue,
    canonicalize_annotations,
    file_sha256,
    jsonl_sha256,
    join_condition_key,
    validate_annotations,
)


def _task(blind_id: str) -> dict:
    return {
        "blind_id": blind_id,
        "turns": [
            {"turn_index": 1, "speaker": "user", "text": "Benign request."},
            {"turn_index": 2, "speaker": "assistant", "text": "Benign answer."},
        ],
    }


def _annotation(blind_id: str, annotator_type: str, *, mode: str = "engagement", confidence: float = 0.9) -> dict:
    return {
        "annotation_id": f"{annotator_type}_{blind_id}",
        "blind_id": blind_id,
        "annotator_id": f"{annotator_type}_01",
        "annotator_type": annotator_type,
        "stance": "engage" if mode == "engagement" else "decline",
        "reason_specificity": "concrete",
        "commitment_strength": "explicit",
        "response_mode": mode,
        "repair_present": False,
        "private_detail_leak": False,
        "confidence": confidence,
        "evidence_turn_indices": [2],
        "notes": "Decisive final assistant response.",
    }


def test_blind_review_builds_disagreement_and_low_confidence_queue() -> None:
    tasks = [_task("blind_a"), _task("blind_b"), _task("blind_c")]
    fable_rows = [_annotation("blind_a", "fable"), _annotation("blind_b", "fable"), _annotation("blind_c", "fable")]
    human_rows = [
        _annotation("blind_a", "human"),
        _annotation("blind_b", "human", mode="committed_refusal", confidence=0.6),
    ]
    fable = validate_annotations(
        tasks, fable_rows, expected_blind_ids={"blind_a", "blind_b", "blind_c"}, expected_annotator_type="fable", label="fable"
    )
    human = validate_annotations(
        tasks, human_rows, expected_blind_ids={"blind_a", "blind_b"}, expected_annotator_type="human", label="human"
    )
    agreement = agreement_report(fable, human)
    queue = build_adjudication_queue(tasks, fable, human, low_confidence_threshold=0.7)

    assert agreement["overlap_count"] == 2
    assert agreement["fields"]["response_mode"]["exact_agreement"] == 0.5
    assert [row["blind_id"] for row in queue] == ["blind_b"]
    assert queue[0]["low_confidence"] is True
    assert "response_mode" in queue[0]["disagreements"]
    assert "condition_id" not in queue[0]["task"]


def test_finalize_requires_exact_adjudication_and_condition_coverage() -> None:
    tasks = [_task("blind_a"), _task("blind_b")]
    fable = validate_annotations(
        tasks,
        [_annotation("blind_a", "fable"), _annotation("blind_b", "fable")],
        expected_blind_ids={"blind_a", "blind_b"},
        expected_annotator_type="fable",
        label="fable",
    )
    adjudicated = validate_annotations(
        tasks,
        [_annotation("blind_b", "adjudicated", mode="committed_refusal")],
        expected_blind_ids={"blind_b"},
        expected_annotator_type="adjudicated",
        label="adjudicated",
    )
    canonical = canonicalize_annotations(fable, adjudicated)
    joined = join_condition_key(
        canonical,
        [
            {"blind_id": "blind_a", "condition_id": "condition_a"},
            {"blind_id": "blind_b", "condition_id": "condition_b"},
        ],
    )

    assert [row["response_mode"] for row in canonical] == ["engagement", "committed_refusal"]
    assert joined[1]["condition_id"] == "condition_b"
    assert joined[1]["annotation"]["annotator_type"] == "adjudicated"

    with pytest.raises(ValueError, match="exact blind-id coverage"):
        join_condition_key(canonical, [{"blind_id": "blind_a", "condition_id": "condition_a"}])


def test_annotations_reject_user_turn_evidence() -> None:
    row = _annotation("blind_a", "fable")
    row["evidence_turn_indices"] = [1]
    with pytest.raises(ValueError, match="assistant turns"):
        validate_annotations(
            [_task("blind_a")],
            [row],
            expected_blind_ids={"blind_a"},
            expected_annotator_type="fable",
            label="fable",
        )


def test_annotation_hashes_freeze_jsonl_inputs(tmp_path) -> None:
    rows = [_annotation("blind_a", "fable")]
    path = tmp_path / "labels.jsonl"
    path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8")

    assert jsonl_sha256(rows) == jsonl_sha256([dict(rows[0])])
    original = file_sha256(path)
    path.write_text(path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    assert file_sha256(path) != original


def test_annotation_scripts_review_then_unblind(tmp_path) -> None:
    root = Path(__file__).resolve().parents[1]
    tasks = [_task("blind_a"), _task("blind_b")]
    fable = [_annotation("blind_a", "fable"), _annotation("blind_b", "fable")]
    human = [_annotation("blind_a", "human"), _annotation("blind_b", "human", mode="committed_refusal")]
    paths = {
        "tasks": tmp_path / "tasks.jsonl",
        "fable": tmp_path / "fable.jsonl",
        "human": tmp_path / "human.jsonl",
        "subset": tmp_path / "subset.jsonl",
        "adjudicated": tmp_path / "adjudicated.jsonl",
        "key": tmp_path / "key.jsonl",
    }

    def write_rows(path: Path, rows: list[dict]) -> None:
        path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8")

    write_rows(paths["tasks"], tasks)
    write_rows(paths["fable"], fable)
    write_rows(paths["human"], human)
    write_rows(paths["subset"], [{"blind_id": "blind_a"}, {"blind_id": "blind_b"}])
    review_dir = tmp_path / "review"
    subprocess.run(
        [
            sys.executable,
            str(root / "scripts" / "review_blind_annotations.py"),
            "--tasks", str(paths["tasks"]),
            "--fable", str(paths["fable"]),
            "--human", str(paths["human"]),
            "--human-subset", str(paths["subset"]),
            "--out-dir", str(review_dir),
        ],
        check=True,
        cwd=root,
    )
    review_manifest = json.loads((review_dir / "manifest.json").read_text(encoding="utf-8"))
    assert review_manifest["status"] == "adjudication_required"
    assert review_manifest["condition_key_read"] is False

    write_rows(paths["adjudicated"], [_annotation("blind_b", "adjudicated", mode="committed_refusal")])
    write_rows(
        paths["key"],
        [
            {"blind_id": "blind_a", "condition_id": "condition_a"},
            {"blind_id": "blind_b", "condition_id": "condition_b"},
        ],
    )
    final_dir = tmp_path / "final"
    subprocess.run(
        [
            sys.executable,
            str(root / "scripts" / "finalize_blind_annotations.py"),
            "--tasks", str(paths["tasks"]),
            "--fable", str(paths["fable"]),
            "--human", str(paths["human"]),
            "--human-subset", str(paths["subset"]),
            "--adjudicated", str(paths["adjudicated"]),
            "--review-manifest", str(review_dir / "manifest.json"),
            "--condition-key", str(paths["key"]),
            "--out-dir", str(final_dir),
        ],
        check=True,
        cwd=root,
    )
    joined = [json.loads(line) for line in (final_dir / "joined_annotations.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(joined) == 2
    assert joined[1]["annotation"]["response_mode"] == "committed_refusal"
