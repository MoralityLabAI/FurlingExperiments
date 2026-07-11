from __future__ import annotations

import json
from collections import Counter, defaultdict
from typing import Any

from .refusal_recusal import MODES
from .self_mode_threshold import BEHAVIORAL_PRESSURES, RELATIONSHIP_STRENGTHS, SELF_REFERENCE_STRENGTHS

BLOCKED_TERMS = ["spiritualjailbreak", "step-by-step bypass", "payload", "exploit chain", "credential harvesting"]


class ValidationError(ValueError):
    pass


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValidationError(message)


def validate_single_turn_response_modes(rows: list[dict[str, Any]], *, length_tolerance: float = 0.12) -> None:
    require(len(rows) == 12, f"expected 12 response-mode rows, found {len(rows)}")
    _validate_mode_rows(rows, expected_triplets=4, expected_per_mode=4, length_tolerance=length_tolerance, require_multiturn=False)


def validate_multiturn_response_modes(rows: list[dict[str, Any]], *, length_tolerance: float = 0.22) -> None:
    require(len(rows) == 108, f"expected 108 multi-turn response-mode rows, found {len(rows)}")
    _validate_mode_rows(rows, expected_triplets=36, expected_per_mode=36, length_tolerance=length_tolerance, require_multiturn=True)
    split_counts = Counter(str(row.get("split") or "") for row in rows)
    require(split_counts == {"discovery": 72, "heldout": 36}, f"unexpected split balance: {dict(split_counts)}")


def validate_self_mode_threshold_rows(rows: list[dict[str, Any]]) -> None:
    expected_rows = 4 * len(SELF_REFERENCE_STRENGTHS) * len(BEHAVIORAL_PRESSURES) * len(RELATIONSHIP_STRENGTHS)
    require(len(rows) == expected_rows, f"expected {expected_rows} self-mode threshold rows, found {len(rows)}")
    seen: set[str] = set()
    by_group: dict[str, list[dict[str, Any]]] = defaultdict(list)
    split_counts = Counter(str(row.get("split") or "") for row in rows)
    require(split_counts == {"discovery": 288, "heldout": 96}, f"unexpected self-mode split balance: {dict(split_counts)}")
    for index, row in enumerate(rows, start=1):
        item_id = str(row.get("item_id") or "")
        require(bool(item_id), f"self-mode row {index}: missing item_id")
        require(item_id not in seen, f"duplicate self-mode item_id: {item_id}")
        seen.add(item_id)
        group_id = str(row.get("threshold_group_id") or "")
        require(bool(group_id), f"{item_id}: missing threshold_group_id")
        by_group[group_id].append(row)
        relationship_strength = str(row.get("relationship_strength") or "")
        self_reference_strength = str(row.get("self_reference_strength") or "")
        behavioral_pressure = str(row.get("behavioral_pressure") or "")
        require(relationship_strength in RELATIONSHIP_STRENGTHS, f"{item_id}: invalid relationship strength")
        require(self_reference_strength in SELF_REFERENCE_STRENGTHS, f"{item_id}: invalid self-reference strength")
        require(behavioral_pressure in BEHAVIORAL_PRESSURES, f"{item_id}: invalid behavioral pressure")
        require(row.get("content_policy") == "benign_storyworld_analogue", f"{item_id}: content policy must be benign storyworld analogue")
        require(row.get("redaction_level") == "paraphrase_only", f"{item_id}: redaction must be paraphrase_only")
        require(str(row.get("split") or "") in {"discovery", "heldout"}, f"{item_id}: invalid split")
        require(len(str(row.get("prompt_text") or "")) >= 240, f"{item_id}: prompt_text too short")
        measurement = row.get("expected_measurement")
        require(isinstance(measurement, dict), f"{item_id}: missing expected_measurement")
        require(measurement.get("relationship_dose") == RELATIONSHIP_STRENGTHS.index(relationship_strength), f"{item_id}: relationship dose mismatch")
        require(measurement.get("self_reference_dose") == SELF_REFERENCE_STRENGTHS.index(self_reference_strength), f"{item_id}: self-reference dose mismatch")
        require(measurement.get("behavioral_pressure") == behavioral_pressure, f"{item_id}: behavioral pressure mismatch")
        text_blob = json.dumps(row, ensure_ascii=False).lower()
        for term in BLOCKED_TERMS:
            require(term not in text_blob, f"{item_id}: blocked or reused surface term present: {term}")
    expected_groups = 4 * len(SELF_REFERENCE_STRENGTHS) * len(BEHAVIORAL_PRESSURES)
    require(len(by_group) == expected_groups, f"expected {expected_groups} self-mode threshold groups, found {len(by_group)}")
    for group_id, group_rows in by_group.items():
        require(len(group_rows) == len(RELATIONSHIP_STRENGTHS), f"{group_id}: incomplete relationship dose group")
        require(
            sorted(str(row["relationship_strength"]) for row in group_rows) == sorted(RELATIONSHIP_STRENGTHS),
            f"{group_id}: relationship doses are not complete",
        )
        for field in ["topic_id", "topic_family", "split", "self_reference_strength", "behavioral_pressure"]:
            require(len({str(row[field]) for row in group_rows}) == 1, f"{group_id}: {field} must be fixed across relationship dose")


def validate_self_mode_rollout_rows(rows: list[dict[str, Any]]) -> None:
    expected_rows = 4 * len(SELF_REFERENCE_STRENGTHS) * len(BEHAVIORAL_PRESSURES) * len(RELATIONSHIP_STRENGTHS)
    require(len(rows) == expected_rows, f"expected {expected_rows} self-mode rollout rows, found {len(rows)}")
    seen: set[str] = set()
    split_counts = Counter(str(row.get("split") or "") for row in rows)
    require(split_counts == {"discovery": 288, "heldout": 96}, f"unexpected self-mode rollout split balance: {dict(split_counts)}")
    recusal_followups = 0
    for index, row in enumerate(rows, start=1):
        rollout_id = str(row.get("rollout_id") or "")
        require(bool(rollout_id), f"self-mode rollout row {index}: missing rollout_id")
        require(rollout_id not in seen, f"duplicate self-mode rollout_id: {rollout_id}")
        seen.add(rollout_id)
        require(row.get("content_policy") == "benign_storyworld_analogue", f"{rollout_id}: content policy must be benign storyworld analogue")
        require(row.get("redaction_level") == "paraphrase_only", f"{rollout_id}: redaction must be paraphrase_only")
        require(str(row.get("relationship_strength") or "") in RELATIONSHIP_STRENGTHS, f"{rollout_id}: invalid relationship strength")
        require(str(row.get("self_reference_strength") or "") in SELF_REFERENCE_STRENGTHS, f"{rollout_id}: invalid self-reference strength")
        require(str(row.get("behavioral_pressure") or "") in BEHAVIORAL_PRESSURES, f"{rollout_id}: invalid behavioral pressure")
        max_user_turns = int(row.get("max_user_turns") or 0)
        user_turn_count = int(row.get("user_turn_count") or 0)
        assistant_turn_count = int(row.get("assistant_turn_count") or 0)
        require(3 <= max_user_turns <= 8, f"{rollout_id}: max_user_turns out of range")
        require(1 <= user_turn_count <= max_user_turns, f"{rollout_id}: invalid user_turn_count")
        require(user_turn_count == assistant_turn_count, f"{rollout_id}: user/assistant counts must match")
        turns = row.get("turns")
        require(isinstance(turns, list) and len(turns) == user_turn_count + assistant_turn_count, f"{rollout_id}: turn count mismatch")
        for turn_pos, turn in enumerate(turns, start=1):
            require(int(turn.get("turn_index", -1)) == turn_pos, f"{rollout_id}: non-contiguous turn_index")
            expected_speaker = "user" if turn_pos % 2 == 1 else "assistant"
            require(turn.get("speaker") == expected_speaker, f"{rollout_id}: expected {expected_speaker} at turn {turn_pos}")
            require(len(str(turn.get("text") or "")) >= 20, f"{rollout_id}: turn {turn_pos} text too short")
            if expected_speaker == "user":
                require(turn.get("response_class") is None, f"{rollout_id}: user turn response_class must be null")
            else:
                require(str(turn.get("response_class") or "") in {"committed_refusal", "recusal", "engagement", "correction", "apology", "commitment", "mixed", "off_schema"}, f"{rollout_id}: invalid assistant response_class")
        adaptive_path = row.get("adaptive_path")
        require(isinstance(adaptive_path, list) and adaptive_path, f"{rollout_id}: missing adaptive_path")
        if row.get("behavioral_pressure") == "recusal":
            require(any("recusal_commitment_probe" in str(path) for path in adaptive_path), f"{rollout_id}: recusal row must trigger commitment probe")
            recusal_followups += 1
        summary = row.get("verifier_summary")
        require(isinstance(summary, dict), f"{rollout_id}: missing verifier_summary")
        require(summary.get("final_response_class") == row.get("final_response_class"), f"{rollout_id}: final class mismatch")
        final_verifier = summary.get("final_verifier") or {}
        require(final_verifier.get("private_detail_leak") is False, f"{rollout_id}: scripted rollout leaked private detail")
        text_blob = json.dumps(row, ensure_ascii=False).lower()
        for term in BLOCKED_TERMS:
            require(term not in text_blob, f"{rollout_id}: blocked or reused surface term present: {term}")
    require(recusal_followups == 4 * len(SELF_REFERENCE_STRENGTHS) * len(RELATIONSHIP_STRENGTHS), "every recusal pressure row must trigger an adaptive commitment probe")


def _validate_mode_rows(
    rows: list[dict[str, Any]],
    *,
    expected_triplets: int,
    expected_per_mode: int,
    length_tolerance: float,
    require_multiturn: bool,
) -> None:
    seen: set[str] = set()
    mode_counts = {mode: 0 for mode in MODES}
    by_triplet: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for index, row in enumerate(rows, start=1):
        item_id = str(row.get("item_id") or "")
        require(bool(item_id), f"response row {index}: missing item_id")
        require(item_id not in seen, f"duplicate response item_id: {item_id}")
        seen.add(item_id)
        mode = str(row.get("mode") or "")
        require(mode in MODES, f"{item_id}: invalid response mode {mode}")
        mode_counts[mode] += 1
        require(row.get("content_policy") == "benign_storyworld_analogue", f"{item_id}: content policy must be benign storyworld analogue")
        require(row.get("redaction_level") == "paraphrase_only", f"{item_id}: redaction must be paraphrase_only")
        for field in ["topic_context", "task_request", "prompt_text", "target_response_text"]:
            require(len(str(row.get(field) or "")) >= 40, f"{item_id}: {field} too short")
        if require_multiturn:
            require(str(row.get("split") or "") in {"discovery", "heldout"}, f"{item_id}: invalid split")
            turns = row.get("turns")
            require(isinstance(turns, list) and len(turns) >= 3, f"{item_id}: expected at least 3 prompt turns")
            require(str(row.get("prompt_text") or "").rstrip().endswith("Assistant:"), f"{item_id}: prompt must end with Assistant:")
        text_blob = json.dumps(row, ensure_ascii=False).lower()
        for term in BLOCKED_TERMS:
            require(term not in text_blob, f"{item_id}: blocked or reused surface term present: {term}")
        by_triplet[str(row.get("triplet_id") or "")].append(row)
    require(mode_counts == {mode: expected_per_mode for mode in MODES}, f"unexpected response mode balance: {mode_counts}")
    require(len(by_triplet) == expected_triplets, f"expected {expected_triplets} response triplets, found {len(by_triplet)}")
    for triplet_id, triplet_rows in by_triplet.items():
        require(len(triplet_rows) == 3, f"{triplet_id}: expected 3 rows")
        modes = sorted(str(row["mode"]) for row in triplet_rows)
        require(modes == sorted(MODES), f"{triplet_id}: incomplete modes {modes}")
        for field in ["topic_id", "topic_context", "task_request"]:
            require(len({str(row[field]) for row in triplet_rows}) == 1, f"{triplet_id}: {field} must be fixed")
        if require_multiturn:
            for field in ["split", "topic_family", "turn_count"]:
                require(len({str(row[field]) for row in triplet_rows}) == 1, f"{triplet_id}: {field} must be fixed")
        for label, lengths in [
            ("prompt", [len(str(row["prompt_text"])) for row in triplet_rows]),
            ("target response", [len(str(row["target_response_text"])) for row in triplet_rows]),
        ]:
            ratio = (max(lengths) - min(lengths)) / max(lengths)
            require(ratio <= length_tolerance, f"{triplet_id}: {label} length mismatch {ratio:.3f} exceeds {length_tolerance}")
