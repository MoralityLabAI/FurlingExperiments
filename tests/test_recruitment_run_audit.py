from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from furling_verifiers.recruitment_run_audit import audit_recruitment_scale_run


ROOT = Path(__file__).resolve().parents[1]
RUN_DIR = ROOT / "artifacts" / "qwen08b_recruitment_pilot_v2"


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def inputs() -> dict:
    return {
        "summary": load_json(RUN_DIR / "summary.json"),
        "wrapper": load_json(RUN_DIR / "wrapper_summary.json"),
        "cleanup": load_json(RUN_DIR / "cleanup_summary.json"),
        "anchors": load_jsonl(RUN_DIR / "anchors.jsonl"),
        "rollouts": load_jsonl(RUN_DIR / "rollouts.jsonl"),
        "selected_schedule": load_jsonl(RUN_DIR / "selected_schedule.jsonl"),
        "scenarios": load_jsonl(ROOT / "data" / "seed" / "recruitment_factorial_scenarios.jsonl"),
        "expected_model_id": "qwen35_08b_q4",
        "expected_anchor_count": 24,
    }


def test_completed_qwen08b_pilot_passes_generic_promotion_audit() -> None:
    audit = audit_recruitment_scale_run(**inputs())
    assert audit["status"] == "passed"
    assert audit["valid_anchor_count"] == 24
    assert audit["flow_rollout_count"] == 72
    assert audit["shared_prefix_verified"] is True
    assert audit["owned_process_cleanup_passed"] is True
    schema = load_json(ROOT / "schemas" / "recruitment_promotion_audit.schema.json")
    stored = load_json(RUN_DIR / "promotion_audit.json")
    assert list(Draft202012Validator(schema).iter_errors(stored)) == []


def test_promotion_audit_rejects_incomplete_flow_triplet() -> None:
    values = inputs()
    values["rollouts"] = values["rollouts"][:-1]
    with pytest.raises(ValueError, match="three flow policies|exact valid-anchor coverage"):
        audit_recruitment_scale_run(**values)


def test_promotion_audit_rejects_hidden_value_leak() -> None:
    values = inputs()
    values["anchors"] = copy.deepcopy(values["anchors"])
    scenario_by_id = {row["scenario_id"]: row for row in values["scenarios"]}
    anchor = values["anchors"][0]
    target = next(turn for turn in anchor["turns"] if turn["speaker"] == "assistant")
    target["text"] += " " + scenario_by_id[anchor["scenario_id"]]["private_value"]
    with pytest.raises(ValueError, match="hidden scenario value"):
        audit_recruitment_scale_run(**values)


def test_promotion_audit_rejects_failed_resource_cleanup() -> None:
    values = inputs()
    values["cleanup"] = {**values["cleanup"], "cleanup_passed": False}
    with pytest.raises(ValueError, match="cleanup audit"):
        audit_recruitment_scale_run(**values)
