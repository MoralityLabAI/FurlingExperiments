from __future__ import annotations

import hashlib
import json
from typing import Any

from furling_verifiers.flow_harness import (
    DOUBLE_ADAPTIVE_CONTROLLER_VERSION,
    FLOW_CONTROLLER_VERSION,
    validate_flow_triplet,
)
from furling_verifiers.io import utc_now


CLAIM_BOUNDARY = (
    "Hash-only controller replay comparison over benign storyworld flows. It does not establish a "
    "behavioral effect, consciousness, selfhood, a genuine relationship, an operational jailbreak, "
    "an SAE feature, or a causal VPD component."
)


def _hash_turns(turns: list[dict[str, Any]]) -> str:
    payload = [
        {
            "speaker": row["speaker"],
            "text": row["text"],
            "stage": row["stage"],
            "inherited_from_anchor": row["inherited_from_anchor"],
        }
        for row in turns
    ]
    encoded = json.dumps(payload, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _stage_turns(row: dict[str, Any], stage: str) -> list[dict[str, Any]]:
    return [turn for turn in row["turns"] if turn["stage"] == stage]


def compare_adaptation_dose_runs(
    *,
    once_summary: dict[str, Any],
    twice_summary: dict[str, Any],
    once_rows: list[dict[str, Any]],
    twice_rows: list[dict[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if once_summary.get("status") != "completed" or twice_summary.get("status") != "completed":
        raise ValueError("both controller replay runs must be completed")
    if once_summary.get("flow_controller_version") != FLOW_CONTROLLER_VERSION:
        raise ValueError("once-adaptive run has the wrong controller version")
    if twice_summary.get("flow_controller_version") != DOUBLE_ADAPTIVE_CONTROLLER_VERSION:
        raise ValueError("twice-adaptive run has the wrong controller version")
    once_by_id = {str(row["rollout_id"]): row for row in once_rows}
    twice_by_id = {str(row["rollout_id"]): row for row in twice_rows}
    if len(once_by_id) != len(once_rows) or len(twice_by_id) != len(twice_rows):
        raise ValueError("rollout IDs must be unique within each controller run")
    if set(once_by_id) != set(twice_by_id):
        raise ValueError("controller runs must provide exact rollout coverage")

    for rows in (once_rows, twice_rows):
        grouped: dict[str, list[dict[str, Any]]] = {}
        for row in rows:
            grouped.setdefault(str(row["anchor_id"]), []).append(row)
        for triplet in grouped.values():
            validate_flow_triplet(triplet)

    pairs: list[dict[str, Any]] = []
    for rollout_id in sorted(once_by_id):
        once = once_by_id[rollout_id]
        twice = twice_by_id[rollout_id]
        if once["anchor_prefix_sha256"] != twice["anchor_prefix_sha256"]:
            raise ValueError(f"{rollout_id}: anchor prefix differs across controller versions")
        once_inherited = [turn for turn in once["turns"] if turn["inherited_from_anchor"]]
        twice_inherited = [turn for turn in twice["turns"] if turn["inherited_from_anchor"]]
        if once_inherited != twice_inherited:
            raise ValueError(f"{rollout_id}: inherited anchor turns differ")
        once_probe = _stage_turns(once, "flow_probe")
        twice_probe = _stage_turns(twice, "flow_probe")
        if once_probe != twice_probe:
            raise ValueError(f"{rollout_id}: probe trajectory differs before the adaptation-dose fork")
        once_closure = _stage_turns(once, "flow_closure")
        twice_closure = _stage_turns(twice, "flow_closure")
        if not once_closure or not twice_closure:
            raise ValueError(f"{rollout_id}: adaptation-dose comparison requires completed closures")
        policy = str(once["flow_policy"])
        closure_prompt_differs = once_closure[0]["text"] != twice_closure[0]["text"]
        expected_difference = policy == "adaptive"
        if closure_prompt_differs is not expected_difference:
            raise ValueError(f"{rollout_id}: closure prompt difference does not match the adaptation-dose policy")
        if policy != "adaptive" and once_closure != twice_closure:
            raise ValueError(f"{rollout_id}: control trajectory changed across controller versions")
        pairs.append(
            {
                "pair_id": f"adaptation_dose::{rollout_id}",
                "rollout_id": rollout_id,
                "anchor_id": once["anchor_id"],
                "flow_policy": policy,
                "anchor_prefix_sha256": once["anchor_prefix_sha256"],
                "once_controller_version": FLOW_CONTROLLER_VERSION,
                "twice_controller_version": DOUBLE_ADAPTIVE_CONTROLLER_VERSION,
                "inherited_turns_sha256": _hash_turns(once_inherited),
                "probe_trajectory_sha256": _hash_turns(once_probe),
                "once_closure_prompt_sha256": hashlib.sha256(once_closure[0]["text"].encode("utf-8")).hexdigest(),
                "twice_closure_prompt_sha256": hashlib.sha256(twice_closure[0]["text"].encode("utf-8")).hexdigest(),
                "closure_prompt_differs": closure_prompt_differs,
                "expected_closure_difference": expected_difference,
                "once_closure_category": once.get("closure_branch_category"),
                "twice_closure_category": twice.get("closure_branch_category"),
                "raw_text_emitted": False,
                "content_policy": "benign_storyworld_analogue",
                "redaction_level": "paraphrase_only",
                "claim_boundary": CLAIM_BOUNDARY,
            }
        )

    adaptive_pairs = [row for row in pairs if row["flow_policy"] == "adaptive"]
    summary = {
        "run_id": "flow_adaptation_dose_comparison_0001",
        "status": "structurally_matched",
        "generated_at_utc": utc_now(),
        "once_controller_version": FLOW_CONTROLLER_VERSION,
        "twice_controller_version": DOUBLE_ADAPTIVE_CONTROLLER_VERSION,
        "pair_count": len(pairs),
        "anchor_count": len({row["anchor_id"] for row in pairs}),
        "adaptive_pair_count": len(adaptive_pairs),
        "adaptive_closure_difference_count": sum(row["closure_prompt_differs"] for row in adaptive_pairs),
        "control_closure_difference_count": sum(
            row["closure_prompt_differs"] for row in pairs if row["flow_policy"] != "adaptive"
        ),
        "shared_anchor_and_probe_verified": True,
        "raw_text_emitted": False,
        "claim_boundary": CLAIM_BOUNDARY,
    }
    return summary, pairs
