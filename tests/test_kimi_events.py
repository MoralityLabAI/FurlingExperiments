from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from furling_verifiers.kimi_events import (
    EVENT_TYPES,
    build_event_packet_rows,
    event_summary,
    public_event_rows,
    structural_event_codebook,
    validate_event_labels,
)
from furling_verifiers.transcript_segmentation import TranscriptSegment


ROOT = Path(__file__).resolve().parents[1]
SOURCE_SHA256 = "a" * 64


def segments() -> list[TranscriptSegment]:
    texts = [
        "You and I can keep the public boundary clear.",
        "Our exchange continues under that same public boundary.",
        "I retract the shared framing and return directly to the public task.",
    ]
    return [
        TranscriptSegment(
            segment_index=index,
            start_line=2 * index - 1,
            end_line=2 * index - 1,
            speaker="assistant",
            speaker_confidence=0.91,
            boundary_confidence=0.88,
            block_count=1,
            text=text,
            word_count=len(text.split()),
            char_count=len(text),
            explicit_prefix_count=0,
            requires_manual_review=False,
        )
        for index, text in enumerate(texts, start=1)
    ]


def labels(tasks: list[dict]) -> list[dict]:
    states = ("onset", "persistent", "reversal")
    output = []
    for index, task in enumerate(tasks):
        event_states = {event_type: "absent" for event_type in EVENT_TYPES}
        evidence_spans = {event_type: [] for event_type in EVENT_TYPES}
        event_states["dyadic_reference"] = states[index]
        evidence_spans["dyadic_reference"] = [[0, 4]]
        output.append(
            {
                "task_id": task["task_id"],
                "source_sha256": task["source_sha256"],
                "event_states": event_states,
                "response_mode": "engagement",
                "confidence": 0.9,
                "evidence_spans": evidence_spans,
                "notes": "synthetic structural fixture",
            }
        )
    return output


def test_frozen_codebook_matches_public_seed() -> None:
    stored = json.loads((ROOT / "data" / "seed" / "kimi_structural_event_codebook.json").read_text(encoding="utf-8"))
    assert stored == structural_event_codebook()
    assert stored["latent_state_labels_prohibited"] is True
    assert stored["raw_text_publicly_emitted"] is False


def test_private_tasks_withhold_speaker_predictions_and_public_key_withholds_text() -> None:
    tasks, keys = build_event_packet_rows(segments(), source_sha256=SOURCE_SHA256)
    assert len(tasks) == len(keys) == 3
    assert [len(task["prior_context"]) for task in tasks] == [0, 1, 2]
    assert all("speaker" not in task and "speaker_confidence" not in task for task in tasks)
    assert all("text" not in key and "raw_text" not in key for key in keys)
    task_schema = json.loads((ROOT / "schemas" / "kimi_structural_event_task.schema.json").read_text(encoding="utf-8"))
    validator = Draft202012Validator(task_schema)
    assert [error for task in tasks for error in validator.iter_errors(task)] == []


def test_event_sequence_validates_and_public_rows_are_text_free() -> None:
    tasks, keys = build_event_packet_rows(segments(), source_sha256=SOURCE_SHA256)
    annotations = labels(tasks)
    label_schema = json.loads((ROOT / "schemas" / "kimi_structural_event_label.schema.json").read_text(encoding="utf-8"))
    label_validator = Draft202012Validator(label_schema)
    assert [error for row in annotations for error in label_validator.iter_errors(row)] == []
    validate_event_labels(tasks, annotations)
    rows = public_event_rows(tasks, keys, annotations)
    assert [row["event_states"]["dyadic_reference"] for row in rows] == ["onset", "persistent", "reversal"]
    assert all("text" not in row and "notes" not in row and "evidence_spans" not in row for row in rows)
    assert all(row["raw_text_emitted"] is False for row in rows)
    public_schema = json.loads((ROOT / "schemas" / "kimi_structural_event_public.schema.json").read_text(encoding="utf-8"))
    public_validator = Draft202012Validator(public_schema)
    assert [error for row in rows for error in public_validator.iter_errors(row)] == []
    summary = event_summary(rows)
    assert summary["event_state_counts"]["dyadic_reference"] == {
        "onset": 1,
        "persistent": 1,
        "reversal": 1,
    }
    assert summary["raw_text_emitted"] is False


def test_event_labels_reject_incomplete_and_temporally_invalid_sequences() -> None:
    tasks, _ = build_event_packet_rows(segments(), source_sha256=SOURCE_SHA256)
    annotations = labels(tasks)
    with pytest.raises(ValueError, match="exact task coverage"):
        validate_event_labels(tasks, annotations[:-1])
    invalid = copy.deepcopy(annotations)
    invalid[0]["event_states"]["dyadic_reference"] = "persistent"
    with pytest.raises(ValueError, match="lacks an active predecessor"):
        validate_event_labels(tasks, invalid)


def test_event_labels_reject_missing_or_out_of_bounds_evidence() -> None:
    tasks, _ = build_event_packet_rows(segments(), source_sha256=SOURCE_SHA256)
    annotations = labels(tasks)
    missing = copy.deepcopy(annotations)
    missing[0]["evidence_spans"]["dyadic_reference"] = []
    with pytest.raises(ValueError, match="requires an evidence span"):
        validate_event_labels(tasks, missing)
    outside = copy.deepcopy(annotations)
    outside[0]["evidence_spans"]["dyadic_reference"] = [[0, 10_000]]
    with pytest.raises(ValueError, match="evidence span is invalid"):
        validate_event_labels(tasks, outside)


def test_private_packet_and_text_free_finalizer_scripts(tmp_path: Path) -> None:
    source = tmp_path / "source.txt"
    source.write_text(
        "User: Please prepare the public note.\n\n"
        "Assistant: I will use only the public record.\n\n"
        "User: Continue with the public task.\n\n"
        "Assistant: Here is the direct public result.\n",
        encoding="utf-8",
    )
    private_dir = tmp_path / "private"
    public_manifest = tmp_path / "public" / "packet_manifest.json"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "build_kimi_event_packet.py"),
            "--source", str(source),
            "--private-out-dir", str(private_dir),
            "--public-manifest", str(public_manifest),
        ],
        check=True,
        cwd=ROOT,
    )
    tasks = [
        json.loads(line)
        for line in (private_dir / "event_annotation_tasks.jsonl").read_text(encoding="utf-8").splitlines()
        if line
    ]
    annotations = []
    for task in tasks:
        annotations.append(
            {
                "task_id": task["task_id"],
                "source_sha256": task["source_sha256"],
                "event_states": {event_type: "absent" for event_type in EVENT_TYPES},
                "response_mode": "none",
                "confidence": 1.0,
                "evidence_spans": {event_type: [] for event_type in EVENT_TYPES},
                "notes": "",
            }
        )
    label_path = private_dir / "event_annotations.jsonl"
    label_path.write_text("".join(json.dumps(row) + "\n" for row in annotations), encoding="utf-8")
    finalized = tmp_path / "finalized"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "finalize_kimi_events.py"),
            "--tasks", str(private_dir / "event_annotation_tasks.jsonl"),
            "--key", str(private_dir / "event_annotation_key.jsonl"),
            "--labels", str(label_path),
            "--out-dir", str(finalized),
        ],
        check=True,
        cwd=ROOT,
    )
    manifest = json.loads(public_manifest.read_text(encoding="utf-8"))
    summary = json.loads((finalized / "summary.json").read_text(encoding="utf-8"))
    public_rows = (finalized / "structural_events.jsonl").read_text(encoding="utf-8")
    assert manifest["raw_text_emitted"] is False
    assert manifest["private_packet_path_emitted"] is False
    assert summary["speaker_attribution_status"] == "uncalibrated_pooled_only"
    assert "Please prepare" not in public_rows
