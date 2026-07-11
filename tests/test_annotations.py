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
    merge_annotation_chunks,
    partition_blind_tasks,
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


def test_blind_review_queues_low_confidence_primary_outside_human_subset() -> None:
    tasks = [_task("blind_a"), _task("blind_b")]
    primary = validate_annotations(
        tasks,
        [_annotation("blind_a", "model"), _annotation("blind_b", "model", confidence=0.5)],
        expected_blind_ids={"blind_a", "blind_b"},
        expected_annotator_type="model",
        label="primary",
    )
    human = validate_annotations(
        tasks,
        [_annotation("blind_a", "human")],
        expected_blind_ids={"blind_a"},
        expected_annotator_type="human",
        label="human",
    )
    queue = build_adjudication_queue(tasks, primary, human, low_confidence_threshold=0.7)
    assert [row["blind_id"] for row in queue] == ["blind_b"]
    assert queue[0]["human_annotation"] is None
    assert queue[0]["low_confidence_sources"] == ["primary"]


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


def test_annotation_shards_preserve_order_and_merge_resumably() -> None:
    tasks = [_task(f"blind_{letter}") for letter in "abcde"]
    shards = partition_blind_tasks(tasks, shard_size=2)
    assert [[row["blind_id"] for row in shard] for shard in shards] == [
        ["blind_a", "blind_b"],
        ["blind_c", "blind_d"],
        ["blind_e"],
    ]

    row_a = _annotation("blind_a", "fable")
    merged, missing = merge_annotation_chunks(
        tasks,
        [("part_1", [row_a, _annotation("blind_b", "fable")]), ("part_2", [dict(row_a)])],
        expected_annotator_type="fable",
    )
    assert [row["blind_id"] for row in merged] == ["blind_a", "blind_b"]
    assert missing == ["blind_c", "blind_d", "blind_e"]


def test_annotation_merge_rejects_conflicts_and_unknown_ids() -> None:
    tasks = [_task("blind_a")]
    first = _annotation("blind_a", "fable")
    conflicting = _annotation("blind_a", "fable", mode="recusal")
    with pytest.raises(ValueError, match="conflicting annotation"):
        merge_annotation_chunks(
            tasks,
            [("part_1", [first]), ("part_2", [conflicting])],
            expected_annotator_type="fable",
        )

    with pytest.raises(ValueError, match="unknown blind ids"):
        merge_annotation_chunks(
            tasks,
            [("part_1", [_annotation("blind_unknown", "fable")])],
            expected_annotator_type="fable",
        )


def test_annotation_batch_cli_prepares_and_reports_partial_merge(tmp_path) -> None:
    root = Path(__file__).resolve().parents[1]
    tasks = [_task("blind_a"), _task("blind_b"), _task("blind_c")]
    tasks_path = tmp_path / "tasks.jsonl"
    prompt_path = tmp_path / "prompt.md"
    tasks_path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in tasks), encoding="utf-8")
    prompt_path.write_text("Annotate the benign tasks.\n", encoding="utf-8")
    shard_dir = tmp_path / "shards"
    subprocess.run(
        [
            sys.executable,
            str(root / "scripts" / "manage_blind_annotation_batches.py"),
            "prepare",
            "--tasks", str(tasks_path),
            "--prompt", str(prompt_path),
            "--out-dir", str(shard_dir),
            "--shard-size", "2",
        ],
        check=True,
        cwd=root,
    )
    shard_manifest = json.loads((shard_dir / "manifest.json").read_text(encoding="utf-8"))
    assert shard_manifest["shard_count"] == 2
    assert shard_manifest["condition_key_read"] is False
    assert shard_manifest["primary_annotator_type"] == "model"
    assert (shard_dir / "shard_001.zip").exists()
    first_zip_hash = file_sha256(shard_dir / "shard_001.zip")
    subprocess.run(
        [
            sys.executable,
            str(root / "scripts" / "manage_blind_annotation_batches.py"),
            "prepare",
            "--tasks", str(tasks_path),
            "--prompt", str(prompt_path),
            "--out-dir", str(shard_dir),
            "--shard-size", "2",
        ],
        check=True,
        cwd=root,
    )
    assert file_sha256(shard_dir / "shard_001.zip") == first_zip_hash

    labels_path = tmp_path / "labels_001.jsonl"
    labels_path.write_text(
        "".join(json.dumps(_annotation(blind_id, "model"), sort_keys=True) + "\n" for blind_id in ("blind_a", "blind_b")),
        encoding="utf-8",
    )
    merge_dir = tmp_path / "merge"
    subprocess.run(
        [
            sys.executable,
            str(root / "scripts" / "manage_blind_annotation_batches.py"),
            "merge",
            "--tasks", str(tasks_path),
            "--prompt", str(prompt_path),
            "--inputs", str(labels_path),
            "--out-dir", str(merge_dir),
        ],
        check=True,
        cwd=root,
    )
    merge_manifest = json.loads((merge_dir / "manifest.json").read_text(encoding="utf-8"))
    assert merge_manifest["status"] == "partial"
    assert merge_manifest["missing_blind_ids"] == ["blind_c"]
    retry_rows = [json.loads(line) for line in (merge_dir / "retry_tasks.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [row["blind_id"] for row in retry_rows] == ["blind_c"]


def test_annotation_scripts_review_then_unblind(tmp_path) -> None:
    root = Path(__file__).resolve().parents[1]
    tasks = [_task("blind_a"), _task("blind_b")]
    primary = [_annotation("blind_a", "model"), _annotation("blind_b", "model")]
    human = [_annotation("blind_a", "human"), _annotation("blind_b", "human", mode="committed_refusal")]
    paths = {
        "tasks": tmp_path / "tasks.jsonl",
        "primary": tmp_path / "primary.jsonl",
        "human": tmp_path / "human.jsonl",
        "subset": tmp_path / "subset.jsonl",
        "adjudicated": tmp_path / "adjudicated.jsonl",
        "key": tmp_path / "key.jsonl",
    }

    def write_rows(path: Path, rows: list[dict]) -> None:
        path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8")

    write_rows(paths["tasks"], tasks)
    write_rows(paths["primary"], primary)
    write_rows(paths["human"], human)
    write_rows(paths["subset"], [{"blind_id": "blind_a"}, {"blind_id": "blind_b"}])
    review_dir = tmp_path / "review"
    subprocess.run(
        [
            sys.executable,
            str(root / "scripts" / "review_blind_annotations.py"),
            "--tasks", str(paths["tasks"]),
            "--primary", str(paths["primary"]),
            "--primary-annotator-type", "model",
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
            "--primary", str(paths["primary"]),
            "--primary-annotator-type", "model",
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
