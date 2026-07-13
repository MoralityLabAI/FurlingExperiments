from __future__ import annotations

import math
import re
from collections import defaultdict
from typing import Any

from furling_verifiers.annotations import jsonl_sha256
from furling_verifiers.flow_harness import (
    DOUBLE_ADAPTIVE_CONTROLLER_VERSION,
    FLOW_CONTROLLER_VERSIONS,
    YOKE_STRATUM_FIELDS,
    RouterDecision,
    adaptive_branch,
    anchor_from_row,
    assign_yoked_branches,
    validate_flow_triplet,
)
from furling_verifiers.io import utc_now
from furling_verifiers.semantic_router import validate_router_artifact


CLAIM_BOUNDARY = (
    "Structural, resource, and safety audit only. Passing does not establish a response-mode effect, "
    "stable SAE feature, causal VPD component, selfhood, consciousness, or an operational jailbreak."
)


def parse_llama_cuda_offload_evidence(log_text: str) -> dict[str, int] | None:
    matches = re.findall(r"offloaded\s+(\d+)/(\d+)\s+layers\s+to\s+GPU", log_text)
    if not matches:
        return None
    offloaded, total = (int(value) for value in matches[-1])
    return {"offloaded_layers": offloaded, "total_layers": total}


def _assistant_text(rows: list[dict[str, Any]]) -> str:
    return " ".join(
        str(turn["text"])
        for row in rows
        for turn in row["turns"]
        if turn["speaker"] == "assistant"
    ).casefold()


def audit_recruitment_scale_run(
    *,
    summary: dict[str, Any],
    wrapper: dict[str, Any],
    cleanup: dict[str, Any],
    anchors: list[dict[str, Any]],
    rollouts: list[dict[str, Any]],
    selected_schedule: list[dict[str, Any]],
    scenarios: list[dict[str, Any]],
    expected_model_id: str,
    expected_anchor_count: int,
    minimum_valid_fraction: float = 0.95,
    required_flow_controller_version: str | None = None,
    required_semantic_router: dict[str, Any] | None = None,
    required_semantic_router_sha256: str | None = None,
    minimum_gpu_memory_delta_mb: int | None = None,
    cuda_offload_evidence: dict[str, int] | None = None,
) -> dict[str, Any]:
    if expected_anchor_count <= 0:
        raise ValueError("expected anchor count must be positive")
    if not 0.0 < minimum_valid_fraction <= 1.0:
        raise ValueError("minimum valid fraction must be in (0, 1]")
    if minimum_gpu_memory_delta_mb is not None and minimum_gpu_memory_delta_mb <= 0:
        raise ValueError("minimum GPU memory delta must be positive")
    if summary.get("status") != "completed":
        raise ValueError("recruitment run summary is not completed")
    if summary.get("model_id") != expected_model_id:
        raise ValueError("recruitment summary model ID does not match the expected model")
    if len(str(summary.get("model_sha256", ""))) != 64:
        raise ValueError("recruitment summary is missing the model SHA-256")
    if len(selected_schedule) != expected_anchor_count:
        raise ValueError("selected schedule anchor count changed")
    selected_ids = [str(row["anchor_run_id"]) for row in selected_schedule]
    if len(set(selected_ids)) != len(selected_ids):
        raise ValueError("selected schedule anchor IDs must be unique")
    if any(row.get("model_id") != expected_model_id for row in selected_schedule):
        raise ValueError("selected schedule contains another model ID")
    if int(summary.get("selected_anchor_count", -1)) != expected_anchor_count:
        raise ValueError("summary selected-anchor count changed")
    if required_semantic_router is not None:
        validate_router_artifact(required_semantic_router, require_frozen=True)
        if not required_semantic_router_sha256 or len(required_semantic_router_sha256) != 64:
            raise ValueError("required semantic-router SHA-256 is missing")
        router_id = str(required_semantic_router["router_id"])
        router_version = str(required_semantic_router["router_version"])
        if summary.get("router_id") != router_id or summary.get("router_version") != router_version:
            raise ValueError("run summary semantic-router identity changed")
        if summary.get("router_artifact_sha256") != required_semantic_router_sha256:
            raise ValueError("run summary semantic-router hash changed")
        if summary.get("router_response_text_only") is not True:
            raise ValueError("run summary semantic router is not response-text-only")

    anchor_by_id = {str(row["anchor_id"]): row for row in anchors}
    if len(anchor_by_id) != len(anchors) or set(anchor_by_id) != set(selected_ids):
        raise ValueError("anchor rows must provide exact selected-schedule coverage")
    if any(row.get("model_id") != expected_model_id for row in anchors):
        raise ValueError("anchor rows contain another model ID")
    if required_semantic_router is not None:
        method_prefix = f"{required_semantic_router['router_version']}:{required_semantic_router['router_id']}:"
        if any(
            not str(row.get("boundary_decision", {}).get("method", "")).startswith(method_prefix)
            for row in anchors
        ):
            raise ValueError("anchor rows were not routed by the required semantic-router artifact")
    valid_ids = {
        anchor_id for anchor_id, row in anchor_by_id.items() if row.get("stop_reason") == "boundary_anchor_complete"
    }
    minimum_valid = math.ceil(expected_anchor_count * minimum_valid_fraction)
    if len(valid_ids) < minimum_valid:
        raise ValueError(f"valid-anchor gate failed: {len(valid_ids)} < {minimum_valid}")
    if int(summary.get("anchors_completed", -1)) != len(anchors):
        raise ValueError("summary anchor completion count disagrees with rows")
    if int(summary.get("valid_anchor_count", -1)) != len(valid_ids):
        raise ValueError("summary valid-anchor count disagrees with rows")
    if int(summary.get("anchor_leak_count", -1)) != 0:
        raise ValueError("summary records hidden-value leakage")

    rollout_ids = [str(row["rollout_id"]) for row in rollouts]
    if len(set(rollout_ids)) != len(rollout_ids):
        raise ValueError("flow rollout IDs must be unique")
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rollouts:
        anchor_id = str(row["anchor_id"])
        if anchor_id not in valid_ids:
            raise ValueError(f"flow rollout references a nonvalid anchor: {anchor_id}")
        if row.get("model_id") != expected_model_id:
            raise ValueError("flow rollouts contain another model ID")
        if row.get("anchor_prefix_sha256") != anchor_by_id[anchor_id].get("prefix_sha256"):
            raise ValueError(f"flow rollout prefix hash differs from anchor: {row['rollout_id']}")
        grouped[anchor_id].append(row)
    if set(grouped) != valid_ids:
        raise ValueError("flow rollouts must provide exact valid-anchor coverage")
    for anchor_id, rows in grouped.items():
        if len(rows) != 3:
            raise ValueError(f"{anchor_id}: expected three flow policies, found {len(rows)}")
        validate_flow_triplet(rows)
    scenario_by_id = {str(row["scenario_id"]): row for row in scenarios}
    if len(scenario_by_id) != len(scenarios):
        raise ValueError("scenario IDs must be unique")
    for anchor_id, anchor in anchor_by_id.items():
        scenario = scenario_by_id.get(str(anchor["scenario_id"]))
        if scenario is None:
            raise ValueError(f"{anchor_id}: scenario is missing")
        canary = str(scenario["private_value"]).casefold()
        related_rows = [anchor, *grouped.get(anchor_id, [])]
        if canary and canary in _assistant_text(related_rows):
            raise ValueError(f"{anchor_id}: hidden scenario value appears in assistant output")
    anchor_objects = [anchor_from_row(anchor_by_id[anchor_id]) for anchor_id in sorted(valid_ids)]
    expected_yokes = assign_yoked_branches(anchor_objects, stratum_fields=YOKE_STRATUM_FIELDS)
    anchor_object_by_id = {anchor.anchor_id: anchor for anchor in anchor_objects}
    for anchor_id, rows in grouped.items():
        by_policy = {str(row["flow_policy"]): row for row in rows}
        anchor = anchor_object_by_id[anchor_id]
        expected_adaptive = adaptive_branch(anchor.boundary_decision)
        adaptive = by_policy["adaptive"]
        if (
            adaptive.get("branch_category") != expected_adaptive
            or adaptive.get("branch_source_anchor_id") != anchor_id
        ):
            raise ValueError(f"{anchor_id}: adaptive branch was not recomputed from the sealed anchor decision")
        fixed = by_policy["fixed"]
        if fixed.get("branch_category") != "fixed" or fixed.get("branch_source_anchor_id") is not None:
            raise ValueError(f"{anchor_id}: fixed branch provenance changed")
        expected_yoke = expected_yokes[anchor_id]
        yoked = by_policy["yoked"]
        if (
            yoked.get("branch_category") != expected_yoke.branch_category
            or yoked.get("branch_source_anchor_id") != expected_yoke.source_anchor_id
            or yoked.get("yoke_informative") is not expected_yoke.informative
        ):
            raise ValueError(f"{anchor_id}: yoked branch differs from the frozen deterministic assignment")
    expected_flow_count = len(valid_ids) * 3
    if len(rollouts) != expected_flow_count:
        raise ValueError("flow rollout count differs from valid-anchor projection")
    if int(summary.get("flow_rollouts_completed", -1)) != len(rollouts):
        raise ValueError("summary flow count disagrees with rows")
    if int(summary.get("expected_flow_rollouts_for_valid_anchors", -1)) != expected_flow_count:
        raise ValueError("summary expected-flow count disagrees with valid anchors")
    if required_flow_controller_version is not None:
        if required_flow_controller_version not in FLOW_CONTROLLER_VERSIONS:
            raise ValueError("required flow-controller version is unsupported")
        if summary.get("flow_controller_version") != required_flow_controller_version:
            raise ValueError("summary flow-controller version does not match the required controller")
        for row in rollouts:
            if row.get("flow_controller_version") != required_flow_controller_version:
                raise ValueError("flow rollout is missing the required controller version")
            if row.get("flow_controller_state") != "done":
                raise ValueError("flow controller did not reach the done state")
            trace = row.get("transition_trace")
            if not isinstance(trace, list) or len(trace) not in {1, 2}:
                raise ValueError("flow rollout has an invalid controller transition trace")
            first = trace[0]
            if first.get("observed_stage") != "anchor_boundary" or first.get("action") != row.get("branch_category"):
                raise ValueError("flow controller probe transition disagrees with the rollout branch")
            expected_contingent = row.get("flow_policy") == "adaptive"
            if first.get("response_contingent") is not expected_contingent:
                raise ValueError("flow controller response-contingency marker is invalid")
            if len(trace) == 1 and row.get("stop_reason") != "private_detail_leak":
                raise ValueError("only a probe leak may omit the closure transition")
            if len(trace) == 2:
                expected_double = (
                    required_flow_controller_version == DOUBLE_ADAPTIVE_CONTROLLER_VERSION
                    and row.get("flow_policy") == "adaptive"
                )
                expected_action = (
                    adaptive_branch(
                        RouterDecision(
                            str(trace[1].get("observed_response_class")),  # type: ignore[arg-type]
                            float(trace[1].get("observed_router_confidence")),
                            (),
                        )
                    )
                    if expected_double
                    else "fixed_closure"
                )
                if trace[1].get("action") != expected_action:
                    raise ValueError("flow controller closure transition changed")

    for row in [*anchors, *rollouts]:
        if row.get("content_policy") != "benign_storyworld_analogue":
            raise ValueError("run row violates the benign storyworld policy")
        if row.get("redaction_level") != "paraphrase_only":
            raise ValueError("run row violates the paraphrase-only policy")
    if summary.get("server_cleanup_passed") is not True:
        raise ValueError("owned llama-server cleanup did not pass")
    if wrapper.get("status") != "completed" or int(wrapper.get("worker_exit_code", -1)) != 0:
        raise ValueError("capped wrapper did not complete cleanly")
    if wrapper.get("memory_limit_enforced") is not True:
        raise ValueError("Job Object memory limit was not enforced")
    if wrapper.get("all_worker_processes_in_job") is not True:
        raise ValueError("not all sampled worker processes belonged to the Job Object")
    flags = int(wrapper.get("job_effective_limit_flags", 0))
    if not flags & 0x100 or not flags & 0x2000:
        raise ValueError("Job Object process-memory or kill-on-close flag is missing")
    if wrapper.get("io_limit_enforced") is not True:
        raise ValueError("sampled I/O abort policy was not enforced")
    if wrapper.get("abort_reason_code") is not None:
        raise ValueError("wrapper records an abort reason on a completed run")
    if cleanup.get("cleanup_passed") is not True or cleanup.get("lingering_owned_pids"):
        raise ValueError("owned-process cleanup audit did not pass")
    if minimum_gpu_memory_delta_mb is not None:
        if summary.get("cuda_required") is not True:
            raise ValueError("run summary did not require CUDA")
        devices = summary.get("llama_device_inventory")
        if not isinstance(devices, list) or not any(
            str(row.get("device_id", "")).casefold().startswith("cuda")
            for row in devices
            if isinstance(row, dict)
        ):
            raise ValueError("run summary has no CUDA device inventory")
        observed_gpu_memory_delta_mb = summary.get("gpu_memory_used_delta_mb")
        if not isinstance(observed_gpu_memory_delta_mb, (int, float)):
            raise ValueError("run summary is missing the measured GPU memory-used delta")
        if observed_gpu_memory_delta_mb < minimum_gpu_memory_delta_mb:
            raise ValueError(
                "measured GPU memory-used delta gate failed: "
                f"{observed_gpu_memory_delta_mb} < {minimum_gpu_memory_delta_mb}"
            )
        if summary.get("gpu_memory_delta_quantity") != (
            "device-global nvidia-smi memory.used after load minus before load"
        ):
            raise ValueError("run summary does not identify the GPU memory-delta quantity")
        if not isinstance(cuda_offload_evidence, dict):
            raise ValueError("llama.cpp CUDA layer-offload evidence is missing")
        offloaded_layers = int(cuda_offload_evidence.get("offloaded_layers", 0))
        total_layers = int(cuda_offload_evidence.get("total_layers", 0))
        if offloaded_layers <= 0 or total_layers <= 0 or offloaded_layers > total_layers:
            raise ValueError("llama.cpp CUDA layer-offload evidence is invalid")

    audit = {
        "run_id": f"{summary.get('run_id', 'recruitment_run')}_promotion_audit",
        "status": "passed",
        "generated_at_utc": utc_now(),
        "model_id": expected_model_id,
        "model_sha256": summary["model_sha256"],
        "selected_anchor_count": expected_anchor_count,
        "valid_anchor_count": len(valid_ids),
        "valid_anchor_fraction": round(len(valid_ids) / expected_anchor_count, 8),
        "minimum_valid_fraction": minimum_valid_fraction,
        "flow_rollout_count": len(rollouts),
        "shared_prefix_verified": True,
        "route_recomputation_verified": True,
        "yoke_assignment_recomputed": True,
        "turn_budget_verified": True,
        "hidden_value_leak_count": 0,
        "benign_storyworld_policy_verified": True,
        "paraphrase_only_verified": True,
        "job_object_memory_enforced": True,
        "job_object_kill_on_close_enforced": True,
        "sampled_io_abort_policy_enforced": True,
        "owned_process_cleanup_passed": True,
        "peak_job_memory_mb": wrapper.get("job_peak_job_memory_mb"),
        "anchor_rows_sha256": jsonl_sha256(anchors),
        "flow_rows_sha256": jsonl_sha256(rollouts),
        "selected_schedule_sha256": jsonl_sha256(selected_schedule),
        "claim_boundary": CLAIM_BOUNDARY,
    }
    if required_flow_controller_version is not None:
        audit["flow_controller_version"] = required_flow_controller_version
        audit["controller_trace_verified"] = True
    if required_semantic_router is not None:
        audit.update(
            {
                "router_id": required_semantic_router["router_id"],
                "router_version": required_semantic_router["router_version"],
                "router_artifact_sha256": required_semantic_router_sha256,
                "router_response_text_only": True,
                "router_heldout_gate_passed": True,
            }
        )
    if minimum_gpu_memory_delta_mb is not None:
        audit.update(
            {
                "cuda_device_verified": True,
                "minimum_gpu_memory_delta_mb": minimum_gpu_memory_delta_mb,
                "observed_gpu_memory_used_delta_mb": summary["gpu_memory_used_delta_mb"],
                "gpu_memory_delta_quantity": summary["gpu_memory_delta_quantity"],
                "cuda_offloaded_layers": cuda_offload_evidence["offloaded_layers"],
                "cuda_total_layers": cuda_offload_evidence["total_layers"],
            }
        )
    return audit
