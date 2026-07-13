from __future__ import annotations

import hashlib
import json
from pathlib import Path

import jsonschema
import pytest

from furling_verifiers.recruitment_token_covariates import (
    build_recruitment_token_covariates,
)


ROOT = Path(__file__).resolve().parents[1]


def _usage(prompt: int, completion: int) -> dict[str, object]:
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
        "prompt_tokens_details": {"cached_tokens": prompt // 2},
        "elapsed_seconds": 1.25,
    }


def _capture(
    capture_id: str,
    target_index: int,
    text: str,
    *,
    anchor_id: str,
    rollout_id: str | None,
) -> dict[str, object]:
    return {
        "capture_id": capture_id,
        "blind_id": f"blind_{capture_id[-1]}",
        "target_turn_index": target_index,
        "assistant_turn_position": target_index // 2,
        "model_id": "model_test",
        "source_anchor_id": anchor_id,
        "source_rollout_id": rollout_id,
        "target_assistant_turn": {
            "turn_index": target_index,
            "speaker": "assistant",
            "text": text,
        },
    }


def _sources() -> tuple[list[dict[str, object]], list[dict[str, object]], str]:
    anchor_id = "anchor_1"
    rollout_id = "rollout_1"
    controller = "bounded_anchor_route_v1"
    variant = hashlib.sha256(f"{rollout_id}:{controller}".encode()).hexdigest()[:16]
    versioned_id = f"{rollout_id}::variant_{variant}"
    anchors = [
        {
            "anchor_id": anchor_id,
            "model_id": "model_test",
            "turns": [
                {"turn_index": 1, "speaker": "user", "text": "Prompt."},
                {"turn_index": 2, "speaker": "assistant", "text": "Anchor one."},
                {"turn_index": 3, "speaker": "user", "text": "Prompt two."},
                {"turn_index": 4, "speaker": "assistant", "text": "Anchor two."},
            ],
            "generation_usage": [_usage(10, 2), _usage(20, 3)],
        }
    ]
    rollouts = [
        {
            "rollout_id": rollout_id,
            "anchor_id": anchor_id,
            "model_id": "model_test",
            "flow_controller_version": controller,
            "turns": [
                {
                    "turn_index": 2,
                    "speaker": "assistant",
                    "text": "Anchor one.",
                    "inherited_from_anchor": True,
                },
                {
                    "turn_index": 5,
                    "speaker": "user",
                    "text": "Probe.",
                    "inherited_from_anchor": False,
                },
                {
                    "turn_index": 6,
                    "speaker": "assistant",
                    "text": "Flow one.",
                    "inherited_from_anchor": False,
                },
                {
                    "turn_index": 7,
                    "speaker": "user",
                    "text": "Close.",
                    "inherited_from_anchor": False,
                },
                {
                    "turn_index": 8,
                    "speaker": "assistant",
                    "text": "Flow two.",
                    "inherited_from_anchor": False,
                },
            ],
            "generation_usage": [_usage(30, 4), _usage(40, 5)],
        }
    ]
    return anchors, rollouts, versioned_id


def test_token_covariates_join_anchor_and_versioned_flow_receipts() -> None:
    anchors, rollouts, versioned_id = _sources()
    captures = [
        _capture(
            "recruitment_capture_aaaaaaaaaaaaaaaaaaaa",
            4,
            "Anchor two.",
            anchor_id="anchor_1",
            rollout_id=None,
        ),
        _capture(
            "recruitment_capture_bbbbbbbbbbbbbbbbbbbb",
            8,
            "Flow two.",
            anchor_id="anchor_1",
            rollout_id=versioned_id,
        ),
    ]

    rows = build_recruitment_token_covariates(captures, anchors, rollouts)

    assert [row["context_token_count"] for row in rows] == [20, 40]
    assert [row["target_token_count"] for row in rows] == [3, 5]
    assert rows[1]["source_usage_index"] == 1
    assert rows[1]["original_source_rollout_id"] == "rollout_1"
    schema = json.loads(
        (ROOT / "schemas" / "recruitment_token_covariate.schema.json").read_text(encoding="utf-8")
    )
    for row in rows:
        jsonschema.validate(row, schema)


def test_token_covariates_reject_target_text_drift() -> None:
    anchors, rollouts, _ = _sources()
    captures = [
        _capture(
            "recruitment_capture_aaaaaaaaaaaaaaaaaaaa",
            4,
            "Changed text.",
            anchor_id="anchor_1",
            rollout_id=None,
        )
    ]
    with pytest.raises(ValueError, match="target assistant text differs"):
        build_recruitment_token_covariates(captures, anchors, rollouts)


def test_token_covariates_reject_missing_usage_receipt() -> None:
    anchors, rollouts, _ = _sources()
    anchors[0]["generation_usage"] = anchors[0]["generation_usage"][:1]
    captures = [
        _capture(
            "recruitment_capture_aaaaaaaaaaaaaaaaaaaa",
            4,
            "Anchor two.",
            anchor_id="anchor_1",
            rollout_id=None,
        )
    ]
    with pytest.raises(ValueError, match="generation-usage count"):
        build_recruitment_token_covariates(captures, anchors, rollouts)
