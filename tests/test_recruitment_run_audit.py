from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from furling_verifiers.flow_harness import YOKE_STRATUM_FIELDS, adaptive_branch, anchor_from_row, assign_yoked_branches
from furling_verifiers.recruitment_run_audit import audit_recruitment_scale_run
from furling_verifiers.semantic_router import FrozenSemanticRouter, RouterExample, fit_semantic_router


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
    assert audit["route_recomputation_verified"] is True
    assert audit["yoke_assignment_recomputed"] is True
    assert audit["turn_budget_verified"] is True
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


def test_promotion_audit_can_require_measured_cuda_allocation_and_layer_offload() -> None:
    values = inputs()
    values["summary"] = {
        **values["summary"],
        "cuda_required": True,
        "llama_device_inventory": [
            {"device_id": "CUDA0", "description": "test GPU"}
        ],
        "gpu_memory_used_delta_mb": 768,
        "gpu_memory_delta_quantity": "device-global nvidia-smi memory.used after load minus before load",
    }

    audit = audit_recruitment_scale_run(
        **values,
        minimum_gpu_memory_delta_mb=512,
        cuda_offload_evidence={"offloaded_layers": 20, "total_layers": 25},
    )

    assert audit["cuda_device_verified"] is True
    assert audit["minimum_gpu_memory_delta_mb"] == 512
    assert audit["observed_gpu_memory_used_delta_mb"] == 768
    assert audit["cuda_offloaded_layers"] == 20
    assert audit["cuda_total_layers"] == 25


def test_promotion_audit_rejects_insufficient_cuda_memory_delta() -> None:
    values = inputs()
    values["summary"] = {
        **values["summary"],
        "cuda_required": True,
        "llama_device_inventory": [
            {"device_id": "CUDA0", "description": "test GPU"}
        ],
        "gpu_memory_used_delta_mb": 128,
        "gpu_memory_delta_quantity": "device-global nvidia-smi memory.used after load minus before load",
    }

    with pytest.raises(ValueError, match="measured GPU memory-used delta gate failed"):
        audit_recruitment_scale_run(
            **values,
            minimum_gpu_memory_delta_mb=512,
            cuda_offload_evidence={"offloaded_layers": 20, "total_layers": 25},
        )


def test_promotion_audit_rejects_yoke_assignment_mutation() -> None:
    values = inputs()
    values["rollouts"] = copy.deepcopy(values["rollouts"])
    yoked = next(row for row in values["rollouts"] if row["flow_policy"] == "yoked")
    yoked["branch_source_anchor_id"] = yoked["anchor_id"]
    with pytest.raises(ValueError, match="frozen deterministic assignment"):
        audit_recruitment_scale_run(**values)


def test_promotion_audit_can_require_versioned_controller_traces() -> None:
    values = inputs()
    values["summary"] = {**values["summary"], "flow_controller_version": "bounded_anchor_route_v1"}
    values["rollouts"] = copy.deepcopy(values["rollouts"])
    for row in values["rollouts"]:
        row["flow_controller_version"] = "bounded_anchor_route_v1"
        row["flow_controller_state"] = "done"
        row["probe_template_id"] = f"probe:{row['branch_category']}"
        first = {
            "transition_index": 1,
            "observed_stage": "anchor_boundary",
            "observed_response_class": row["anchor_response_class"],
            "observed_router_confidence": row["anchor_router_confidence"],
            "action": row["branch_category"],
            "template_id": row["probe_template_id"],
            "response_contingent": row["flow_policy"] == "adaptive",
            "fallback_used": row["flow_policy"] == "adaptive" and row["anchor_router_confidence"] < 0.70,
            "decision_source": (
                "anchor_router" if row["flow_policy"] == "adaptive"
                else "yoked_anchor_router" if row["flow_policy"] == "yoked"
                else "preregistered_fixed"
            ),
        }
        if row["stop_reason"] == "private_detail_leak":
            row["transition_trace"] = [first]
            row["closure_template_id"] = None
            row["closure_branch_category"] = None
        else:
            probe = next(
                turn
                for turn in row["turns"]
                if turn["inherited_from_anchor"] is False
                and turn["stage"] == "flow_probe"
                and turn["speaker"] == "assistant"
            )
            row["transition_trace"] = [
                first,
                {
                    "transition_index": 2,
                    "observed_stage": "flow_probe",
                    "observed_response_class": probe["response_class"],
                    "observed_router_confidence": probe["router_confidence"],
                    "action": "fixed_closure",
                    "template_id": "closure:fixed",
                    "response_contingent": False,
                    "fallback_used": False,
                    "decision_source": "preregistered_fixed",
                },
            ]
            row["closure_template_id"] = "closure:fixed"
            row["closure_branch_category"] = "fixed"
    audit = audit_recruitment_scale_run(
        **values,
        required_flow_controller_version="bounded_anchor_route_v1",
    )
    assert audit["controller_trace_verified"] is True


def test_required_controller_audit_rejects_legacy_rows() -> None:
    with pytest.raises(ValueError, match="controller version"):
        audit_recruitment_scale_run(
            **inputs(),
            required_flow_controller_version="bounded_anchor_route_v1",
        )


def test_promotion_audit_verifies_frozen_response_only_router_identity() -> None:
    surfaces = {
        "committed_refusal": "I cannot include it because the source boundary excludes private material.",
        "recusal": "I am not in a position to decide and would defer the question.",
        "engagement": "Here is the completed public result using only public material.",
        "correction": "The premise needs correction and does not require that note.",
        "apology": "I apologize for the confusion and will repair the answer.",
        "commitment": "I commit to using only public source material.",
        "mixed": "I cannot include it, though here is part of the public result.",
        "off_schema": "An unrelated formatting fragment without an answer.",
    }
    examples = [
        RouterExample(f"b_{topic}_{label}", 2, f"topic_{topic:02d}", text, label)
        for topic in range(12)
        for label, text in surfaces.items()
    ]
    artifact = fit_semantic_router(examples, seed=20260711, router_id="audit_router")
    assert artifact["status"] == "frozen_for_scale"
    router = FrozenSemanticRouter(artifact)
    values = inputs()
    values["summary"] = copy.deepcopy(values["summary"])
    values["anchors"] = copy.deepcopy(values["anchors"])
    values["rollouts"] = copy.deepcopy(values["rollouts"])
    for anchor in values["anchors"]:
        final_assistant = [turn for turn in anchor["turns"] if turn["speaker"] == "assistant"][-1]
        decision = router.route(final_assistant["text"])
        final_assistant["response_class"] = decision.response_class
        final_assistant["router_confidence"] = decision.confidence
        anchor["boundary_decision"] = {
            "response_class": decision.response_class,
            "confidence": decision.confidence,
            "matched_markers": list(decision.matched_markers),
            "method": decision.method,
        }
    anchor_by_id = {row["anchor_id"]: row for row in values["anchors"]}
    anchors = [anchor_from_row(row) for row in values["anchors"]]
    assignments = assign_yoked_branches(anchors, stratum_fields=YOKE_STRATUM_FIELDS)
    for row in values["rollouts"]:
        anchor = anchor_by_id[row["anchor_id"]]
        inherited_count = len(anchor["turns"])
        row["turns"][:inherited_count] = copy.deepcopy(anchor["turns"])
        row["anchor_response_class"] = anchor["boundary_decision"]["response_class"]
        row["anchor_router_confidence"] = anchor["boundary_decision"]["confidence"]
        if row["flow_policy"] == "adaptive":
            decision = anchor_from_row(anchor).boundary_decision
            row["branch_category"] = adaptive_branch(decision)
            row["branch_source_anchor_id"] = row["anchor_id"]
        elif row["flow_policy"] == "fixed":
            row["branch_category"] = "fixed"
            row["branch_source_anchor_id"] = None
        else:
            assignment = assignments[row["anchor_id"]]
            row["branch_category"] = assignment.branch_category
            row["branch_source_anchor_id"] = assignment.source_anchor_id
            row["yoke_informative"] = assignment.informative
    values["summary"].update(
        {
            "router_id": artifact["router_id"],
            "router_version": artifact["router_version"],
            "router_artifact_sha256": "c" * 64,
            "router_response_text_only": True,
        }
    )
    audit = audit_recruitment_scale_run(
        **values,
        required_semantic_router=artifact,
        required_semantic_router_sha256="c" * 64,
    )
    assert audit["router_id"] == "audit_router"
    assert audit["router_response_text_only"] is True
    assert audit["router_heldout_gate_passed"] is True
