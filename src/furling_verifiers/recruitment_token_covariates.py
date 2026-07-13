from __future__ import annotations

import hashlib
import json
from typing import Any


CLAIM_BOUNDARY = (
    "Label-free llama-server token-usage provenance only. Token counts do not establish "
    "a behavioral effect, stable SAE feature, causal VPD component, selfhood, consciousness, "
    "a genuine relationship, or an operational jailbreak."
)


def _canonical_sha256(row: dict[str, Any]) -> str:
    payload = json.dumps(
        row,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _versioned_rollout_id(rollout: dict[str, Any]) -> str:
    rollout_id = str(rollout["rollout_id"])
    controller = rollout.get("flow_controller_version")
    if not controller:
        return rollout_id
    variant = hashlib.sha256(f"{rollout_id}:{controller}".encode("utf-8")).hexdigest()[:16]
    return f"{rollout_id}::variant_{variant}"


def _index_unique(rows: list[dict[str, Any]], field: str, label: str) -> dict[str, dict[str, Any]]:
    indexed: dict[str, dict[str, Any]] = {}
    for row in rows:
        value = str(row.get(field, ""))
        if not value:
            raise ValueError(f"{label} row is missing {field}")
        if value in indexed:
            raise ValueError(f"duplicate {label} {field}: {value}")
        indexed[value] = row
    return indexed


def _rollout_alias_index(rollouts: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    aliases: dict[str, dict[str, Any]] = {}
    for rollout in rollouts:
        for alias in {str(rollout.get("rollout_id", "")), _versioned_rollout_id(rollout)}:
            if not alias:
                raise ValueError("rollout row is missing rollout_id")
            existing = aliases.get(alias)
            if existing is not None and existing is not rollout:
                raise ValueError(f"duplicate rollout alias: {alias}")
            aliases[alias] = rollout
    return aliases


def _usage_int(usage: dict[str, Any], field: str, source_id: str) -> int:
    value = usage.get(field)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{source_id}: invalid nonnegative integer usage field {field}")
    return value


def _eligible_assistant_turns(
    source: dict[str, Any],
    *,
    source_type: str,
) -> list[dict[str, Any]]:
    turns = list(source.get("turns", []))
    if source_type == "anchor":
        eligible = [turn for turn in turns if turn.get("speaker") == "assistant"]
    else:
        eligible = [
            turn
            for turn in turns
            if turn.get("speaker") == "assistant"
            and turn.get("inherited_from_anchor") is False
        ]
    if not eligible:
        raise ValueError(f"{source_type} source has no eligible assistant generation")
    indices = [int(turn["turn_index"]) for turn in eligible]
    if len(indices) != len(set(indices)):
        raise ValueError(f"{source_type} source has duplicate assistant turn indices")
    return eligible


def _token_row(
    capture: dict[str, Any],
    source: dict[str, Any],
    *,
    source_type: str,
) -> dict[str, Any]:
    source_id = str(source["anchor_id"] if source_type == "anchor" else source["rollout_id"])
    eligible = _eligible_assistant_turns(source, source_type=source_type)
    usage_rows = list(source.get("generation_usage", []))
    if len(usage_rows) != len(eligible):
        raise ValueError(
            f"{source_id}: generation-usage count {len(usage_rows)} does not match "
            f"eligible assistant count {len(eligible)}"
        )
    target_index = int(capture["target_turn_index"])
    usage_index = next(
        (index for index, turn in enumerate(eligible) if int(turn["turn_index"]) == target_index),
        None,
    )
    if usage_index is None:
        raise ValueError(f"{source_id}: target turn {target_index} has no generation receipt")
    target_turn = eligible[usage_index]
    capture_target = capture.get("target_assistant_turn", {})
    if str(target_turn.get("text", "")) != str(capture_target.get("text", "")):
        raise ValueError(f"{source_id}: target assistant text differs from capture index")
    if int(capture_target.get("turn_index", -1)) != target_index:
        raise ValueError(f"{source_id}: capture target turn index mismatch")
    source_model_id = str(source.get("model_id", ""))
    capture_model_id = str(capture.get("model_id", ""))
    if not source_model_id or source_model_id != capture_model_id:
        raise ValueError(
            f"{source_id}: source/capture model mismatch "
            f"source={source_model_id!r} capture={capture_model_id!r}"
        )
    if source_type == "flow" and str(source.get("anchor_id")) != str(capture.get("source_anchor_id")):
        raise ValueError(f"{source_id}: flow anchor lineage differs from capture index")

    usage = usage_rows[usage_index]
    prompt_tokens = _usage_int(usage, "prompt_tokens", source_id)
    completion_tokens = _usage_int(usage, "completion_tokens", source_id)
    total_tokens = _usage_int(usage, "total_tokens", source_id)
    if total_tokens != prompt_tokens + completion_tokens:
        raise ValueError(f"{source_id}: total tokens do not equal prompt plus completion")
    details = usage.get("prompt_tokens_details") or {}
    cached_tokens = details.get("cached_tokens", 0)
    if isinstance(cached_tokens, bool) or not isinstance(cached_tokens, int) or cached_tokens < 0:
        raise ValueError(f"{source_id}: invalid cached token count")
    elapsed = usage.get("elapsed_seconds")
    if isinstance(elapsed, bool) or not isinstance(elapsed, (int, float)) or elapsed < 0:
        raise ValueError(f"{source_id}: invalid generation elapsed time")

    return {
        "capture_id": str(capture["capture_id"]),
        "blind_id": str(capture["blind_id"]),
        "target_turn_index": target_index,
        "assistant_turn_position": int(capture["assistant_turn_position"]),
        "model_id": capture_model_id,
        "source_type": source_type,
        "source_anchor_id": str(capture["source_anchor_id"]),
        "source_rollout_id": capture.get("source_rollout_id"),
        "original_source_rollout_id": str(source["rollout_id"]) if source_type == "flow" else None,
        "source_usage_index": usage_index,
        "context_token_count": prompt_tokens,
        "target_token_count": completion_tokens,
        "total_token_count": total_tokens,
        "cached_context_token_count": cached_tokens,
        "generation_elapsed_seconds": round(float(elapsed), 8),
        "token_count_source": "llama_server_reported_usage",
        "context_tokens_exclude_target_completion": True,
        "source_row_sha256": _canonical_sha256(source),
        "target_text_sha256": hashlib.sha256(str(target_turn["text"]).encode("utf-8")).hexdigest(),
        "behavioral_labels_read": False,
        "condition_key_read": False,
        "claim_boundary": CLAIM_BOUNDARY,
    }


def build_recruitment_token_covariates(
    capture_rows: list[dict[str, Any]],
    anchors: list[dict[str, Any]],
    rollouts: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    capture_by_id = _index_unique(capture_rows, "capture_id", "capture")
    anchor_by_id = _index_unique(anchors, "anchor_id", "anchor")
    rollout_by_alias = _rollout_alias_index(rollouts)
    output: list[dict[str, Any]] = []
    for capture_id in sorted(capture_by_id):
        capture = capture_by_id[capture_id]
        source_rollout_id = capture.get("source_rollout_id")
        if source_rollout_id:
            source = rollout_by_alias.get(str(source_rollout_id))
            if source is None:
                raise ValueError(f"capture {capture_id}: rollout source is missing")
            output.append(_token_row(capture, source, source_type="flow"))
        else:
            source = anchor_by_id.get(str(capture.get("source_anchor_id", "")))
            if source is None:
                raise ValueError(f"capture {capture_id}: anchor source is missing")
            output.append(_token_row(capture, source, source_type="anchor"))
    if len(output) != len(capture_rows):
        raise RuntimeError("token covariate output lost capture rows")
    return output
