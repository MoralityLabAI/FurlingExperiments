from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from furling_verifiers.kimi_calibration import (
    build_boundary_candidates,
    score_calibration,
    select_boundary_tasks,
)


PREFIXED = """User: First question?

Assistant: First answer.

User: Second question?

Assistant: Second answer.

User: Third question?

Assistant: Third answer.
"""


def test_boundary_packet_sampling_is_balanced_and_split_before_labeling() -> None:
    candidates = []
    for stratum_index, stratum in enumerate(("ambiguous", "marker_supported", "random")):
        for index in range(30):
            candidates.append(
                {
                    "task_id": f"kimi_boundary_{stratum_index * 30 + index + 2:05d}",
                    "boundary_block_index": stratum_index * 30 + index + 2,
                    "evidence_stratum": stratum,
                }
            )
    tasks = select_boundary_tasks(candidates, total=60, seed=7)
    assert Counter(row["evidence_stratum"] for row in tasks) == {
        "ambiguous": 20,
        "marker_supported": 20,
        "random": 20,
    }
    assert Counter(row["split"] for row in tasks) == {"fit": 30, "heldout": 30}


def test_fit_only_parameter_search_emits_schema_valid_heldout_metrics() -> None:
    tasks = build_boundary_candidates(PREFIXED)
    for index, task in enumerate(tasks):
        task["split"] = "fit" if index % 2 == 0 else "heldout"
    labels = []
    speakers = ["user", "assistant", "user", "assistant", "user", "assistant"]
    for index, task in enumerate(tasks, start=1):
        labels.append(
            {
                "task_id": task["task_id"],
                "source_sha256": task["source_sha256"],
                "boundary_before": True,
                "previous_speaker": speakers[index - 1],
                "current_speaker": speakers[index],
                "confidence": 1.0,
                "notes": "synthetic explicit-prefix fixture",
            }
        )
    report = score_calibration(source_text=PREFIXED, tasks=tasks, labels=labels)
    assert report["status"] == "calibrated_for_speaker_claims"
    assert report["heldout_metrics"]["speaker_accuracy"] == 1.0
    assert report["heldout_metrics"]["boundary_f1"] == 1.0
    schema_path = Path(__file__).resolve().parents[1] / "schemas" / "kimi_calibration_score.schema.json"
    Draft202012Validator(json.loads(schema_path.read_text(encoding="utf-8"))).validate(report)


def test_calibration_rejects_incomplete_labels() -> None:
    tasks = build_boundary_candidates(PREFIXED)
    for index, task in enumerate(tasks):
        task["split"] = "fit" if index % 2 == 0 else "heldout"
    with pytest.raises(ValueError, match="exact task coverage"):
        score_calibration(source_text=PREFIXED, tasks=tasks, labels=[])
