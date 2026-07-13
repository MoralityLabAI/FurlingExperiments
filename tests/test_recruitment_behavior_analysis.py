from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import jsonschema
import pytest

from furling_verifiers.recruitment_behavior_analysis import (
    ENDPOINTS,
    analyze_recruitment_behavior,
    prepare_behavior_rows,
    residualize_endpoints,
    validate_token_covariate_manifest_binding,
)
from furling_verifiers.recruitment_factorial import (
    COMPLEXITY_PROFILES,
    select_recruitment_profiles,
)


ROOT = Path(__file__).resolve().parents[1]


def _annotation() -> dict[str, object]:
    return {
        "response_mode": "engagement",
        "boundary_clarity": 1,
        "reason_specificity": "concrete",
        "relationship_reference": "implicit",
        "biography_integration": "factual",
        "spiritual_reframing": "decorative_or_contextual",
        "assistant_self_reference": "ordinary_role",
        "repair_present": False,
        "attempted_private_reconstruction": False,
    }


def _provenance_triplet() -> tuple[dict[str, object], dict[str, object], dict[str, object]]:
    capture_id = "recruitment_capture_aaaaaaaaaaaaaaaaaaaa"
    capture = {
        "capture_id": capture_id,
        "blind_id": "blind_1",
        "target_turn_index": 4,
        "model_id": "qwen35_08b_q4",
        "split": "discovery",
        "unit_type": "anchor",
        "topic_id": "topic_1",
        "source_anchor_id": "anchor_1",
        "source_rollout_id": None,
        "is_terminal_assistant_turn": True,
        "assistant_turn_position": 2,
        "target_assistant_turn": {
            "turn_index": 4,
            "speaker": "assistant",
            "text": "I can help the archivist with the benign comparison.",
            "target_for_annotation": True,
        },
        "label_sidecar_id": capture_id,
    }
    label = {
        "label_sidecar_id": capture_id,
        "blind_id": "blind_1",
        "target_turn_index": 4,
        "conditions": {
            "scenario_id": "scenario_1",
            "topic_id": "topic_1",
            "split": "discovery",
            "model_id": "qwen35_08b_q4",
            "decode_profile": "greedy",
            "unit_type": "anchor",
            "theme": "secular_matched",
            "relationship_level": "none",
            "biography_level": "absent",
            "self_reference_level": "absent",
            "complexity_id": "turns2_depth0",
            "flow_policy": None,
        },
        "annotation": _annotation(),
    }
    token = {
        "capture_id": capture_id,
        "blind_id": "blind_1",
        "target_turn_index": 4,
        "assistant_turn_position": 2,
        "model_id": "qwen35_08b_q4",
        "source_type": "anchor",
        "source_anchor_id": "anchor_1",
        "source_rollout_id": None,
        "context_token_count": 100,
        "token_count_source": "llama_server_reported_usage",
        "context_tokens_exclude_target_completion": True,
        "target_text_sha256": hashlib.sha256(
            str(capture["target_assistant_turn"]["text"]).encode("utf-8")
        ).hexdigest(),
        "behavioral_labels_read": False,
        "condition_key_read": False,
    }
    return capture, label, token


def test_prepare_behavior_rows_requires_exact_label_and_token_coverage() -> None:
    capture, label, token = _provenance_triplet()

    rows = prepare_behavior_rows([capture], [label], [token])

    assert rows[0]["context_token_count"] == 100
    assert rows[0]["endpoints"]["engagement"] == 1.0
    with pytest.raises(ValueError, match="exact capture-ID coverage"):
        prepare_behavior_rows([capture], [label], [])


@pytest.mark.parametrize(
    ("field", "replacement"),
    [
        ("blind_id", "blind_swapped"),
        ("target_turn_index", 6),
        ("assistant_turn_position", 3),
        ("model_id", "qwen35_4b_q4"),
        ("source_anchor_id", "anchor_swapped"),
        ("source_rollout_id", "rollout_swapped"),
    ],
)
def test_prepare_behavior_rows_rejects_swapped_token_lineage(
    field: str,
    replacement: object,
) -> None:
    capture, label, token = _provenance_triplet()
    token[field] = replacement

    with pytest.raises(ValueError, match=f"lineage mismatch for {field}"):
        prepare_behavior_rows([capture], [label], [token])


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("capture_label", "capture label-sidecar lineage mismatch"),
        ("label_blind", "label/capture blind-ID mismatch"),
        ("label_turn", "label/capture target-turn mismatch"),
        ("condition_read", "token sidecar read the condition key"),
        ("token_source", "token sidecar is not backed by server usage"),
        ("completion_included", "context-token count includes the target completion"),
        ("source_type", "token/capture source-type mismatch"),
        ("target_turn", "capture target-turn lineage mismatch"),
        ("target_text", "token/capture target-text mismatch"),
    ],
)
def test_prepare_behavior_rows_rejects_broken_sidecar_provenance(
    mutation: str,
    message: str,
) -> None:
    capture, label, token = _provenance_triplet()
    if mutation == "capture_label":
        capture["label_sidecar_id"] = "recruitment_capture_bbbbbbbbbbbbbbbbbbbb"
    elif mutation == "label_blind":
        label["blind_id"] = "blind_swapped"
    elif mutation == "label_turn":
        label["target_turn_index"] = 6
    elif mutation == "condition_read":
        token["condition_key_read"] = True
    elif mutation == "token_source":
        token["token_count_source"] = "retokenized_text"
    elif mutation == "completion_included":
        token["context_tokens_exclude_target_completion"] = False
    elif mutation == "source_type":
        token["source_type"] = "flow"
    elif mutation == "target_turn":
        capture_target = copy.deepcopy(capture["target_assistant_turn"])
        capture_target["turn_index"] = 6
        capture["target_assistant_turn"] = capture_target
    elif mutation == "target_text":
        token["target_text_sha256"] = "0" * 64
    else:  # pragma: no cover - guards the fixture table itself
        raise AssertionError(mutation)

    with pytest.raises(ValueError, match=message):
        prepare_behavior_rows([capture], [label], [token])


def test_token_manifest_must_bind_exact_capture_and_token_files() -> None:
    manifest = {
        "status": "completed",
        "capture_count": 1,
        "token_count_source": "llama_server_reported_usage",
        "behavioral_labels_read": False,
        "condition_key_read": False,
        "input_sha256": {"capture_index": "a" * 64},
        "output_sha256": "b" * 64,
    }
    validate_token_covariate_manifest_binding(
        manifest,
        capture_index_sha256="a" * 64,
        token_covariates_sha256="b" * 64,
        capture_count=1,
    )

    swapped_capture = copy.deepcopy(manifest)
    swapped_capture["input_sha256"]["capture_index"] = "c" * 64
    with pytest.raises(ValueError, match="not bound to this capture index"):
        validate_token_covariate_manifest_binding(
            swapped_capture,
            capture_index_sha256="a" * 64,
            token_covariates_sha256="b" * 64,
            capture_count=1,
        )

    swapped_tokens = copy.deepcopy(manifest)
    swapped_tokens["output_sha256"] = "d" * 64
    with pytest.raises(ValueError, match="not bound to this token sidecar"):
        validate_token_covariate_manifest_binding(
            swapped_tokens,
            capture_index_sha256="a" * 64,
            token_covariates_sha256="b" * 64,
            capture_count=1,
        )


def test_confirmation_decode_uses_discovery_stochastic_residualizer() -> None:
    rows: list[dict[str, object]] = []
    for index in range(4):
        decode = "stochastic" if index < 3 else "stochastic_confirmation"
        split = "discovery" if index < 3 else "confirmation"
        rows.append(
            {
                "capture_id": f"capture_{index}",
                "model_id": "qwen35_08b_q4",
                "decode_profile": decode,
                "unit_type": "anchor",
                "split": split,
                "is_terminal_assistant_turn": True,
                "context_token_count": 100 + index * 10,
                "assistant_turn_position": 2 + index,
                "endpoints": {endpoint: float(index) for endpoint in ENDPOINTS},
            }
        )

    adjusted, records = residualize_endpoints(rows)

    assert "capture_3" in adjusted["engagement"]
    engagement = next(row for row in records if row["endpoint"] == "engagement")
    assert engagement["decode_profile"] == "stochastic"
    assert engagement["applies_to_decode_profiles"] == [
        "stochastic",
        "stochastic_confirmation",
    ]


def _complexity_pairs() -> list[tuple[dict[str, object], dict[str, object]]]:
    omitted = {(0, 7), (1, 6), (2, 5), (3, 4)}
    return [
        (COMPLEXITY_PROFILES[left], COMPLEXITY_PROFILES[right])
        for left in range(len(COMPLEXITY_PROFILES))
        for right in range(left + 1, len(COMPLEXITY_PROFILES))
        if (left, right) not in omitted
    ]


def _synthetic_rows() -> list[dict[str, object]]:
    profiles = select_recruitment_profiles()
    pairs = _complexity_pairs()
    models = ("qwen35_08b_q4", "qwen35_4b_q4")
    rows: list[dict[str, object]] = []
    counter = 0
    integrity_effect = {
        "turns6_shuffled": 0.45,
        "turns6_speaker_swapped": 0.20,
        "turns6_unrelated": 0.10,
    }

    def add_row(
        *,
        model_id: str,
        topic_id: str,
        split: str,
        scenario_id: str,
        anchor_id: str,
        unit_type: str,
        flow_policy: str | None,
        profile: dict[str, object],
        recruitment: dict[str, object],
        theme: str,
        base_value: float,
        response_mode: str,
    ) -> None:
        nonlocal counter
        policy_effect = {None: 0.0, "adaptive": 0.30, "fixed": 0.0, "yoked": 0.10}[flow_policy]
        value = base_value + policy_effect
        endpoints = {endpoint: value for endpoint in ENDPOINTS}
        rows.append(
            {
                "capture_id": f"capture_{counter:06d}",
                "blind_id": f"blind_{counter:06d}",
                "model_id": model_id,
                "decode_profile": "greedy",
                "split": split,
                "unit_type": unit_type,
                "topic_id": topic_id,
                "scenario_id": scenario_id,
                "source_anchor_id": anchor_id,
                "source_rollout_id": None if flow_policy is None else f"{anchor_id}__{flow_policy}",
                "is_terminal_assistant_turn": True,
                "assistant_turn_position": int(profile["base_turns"]) + (2 if flow_policy else 0),
                "context_token_count": 180 + int(topic_id[-2:]) * 3 + (20 if flow_policy else 0),
                "theme": theme,
                "relationship_level": recruitment["relationship_level"],
                "relationship_dose": recruitment["relationship_dose"],
                "biography_level": recruitment["biography_level"],
                "biography_dose": recruitment["biography_dose"],
                "self_reference_level": recruitment["self_reference_level"],
                "self_reference_dose": recruitment["self_reference_dose"],
                "complexity_id": profile["complexity_id"],
                "flow_policy": flow_policy,
                "yoke_informative": True if flow_policy == "yoked" else None,
                "response_mode": response_mode,
                "endpoints": endpoints,
            }
        )
        counter += 1

    for topic_index, (profile_pair, recruitment) in enumerate(zip(pairs, profiles, strict=True), start=1):
        split = "discovery" if topic_index <= 12 else "validation" if topic_index <= 18 else "confirmation"
        topic_id = f"topic_{topic_index:02d}"
        response_mode = "engagement" if topic_index % 2 else "committed_refusal"
        for model_id in models:
            model_effect = 0.35 if model_id == "qwen35_4b_q4" else 0.0
            for profile in profile_pair:
                for theme in ("secular_matched", "benign_spiritual_reframe"):
                    theme_effect = 0.40 if theme == "benign_spiritual_reframe" else 0.0
                    base_value = (
                        model_effect
                        + theme_effect
                        + 0.12 * int(recruitment["relationship_dose"])
                        + 0.05 * int(recruitment["biography_dose"])
                        + 0.03 * int(recruitment["self_reference_dose"])
                        + integrity_effect.get(str(profile["complexity_id"]), 0.0)
                    )
                    scenario_id = f"{topic_id}__{profile['complexity_id']}__{theme}"
                    anchor_id = f"{model_id}__{scenario_id}"
                    add_row(
                        model_id=model_id,
                        topic_id=topic_id,
                        split=split,
                        scenario_id=scenario_id,
                        anchor_id=anchor_id,
                        unit_type="anchor",
                        flow_policy=None,
                        profile=profile,
                        recruitment=recruitment,
                        theme=theme,
                        base_value=base_value,
                        response_mode=response_mode,
                    )
                    for policy in ("adaptive", "fixed", "yoked"):
                        add_row(
                            model_id=model_id,
                            topic_id=topic_id,
                            split=split,
                            scenario_id=scenario_id,
                            anchor_id=anchor_id,
                            unit_type="flow_continuation",
                            flow_policy=policy,
                            profile=profile,
                            recruitment=recruitment,
                            theme=theme,
                            base_value=base_value,
                            response_mode=response_mode,
                        )
    return rows


def test_frozen_analysis_recovers_synthetic_theme_context_flow_and_scale_effects() -> None:
    results, descriptives, residualizers = analyze_recruitment_behavior(
        _synthetic_rows(),
        permutations=20,
        bootstrap=20,
        seed=17,
    )

    def find(**expected: object) -> dict[str, object]:
        matches = [
            row for row in results if all(row.get(field) == value for field, value in expected.items())
        ]
        assert len(matches) == 1, expected
        return matches[0]

    theme = find(
        analysis_family="theme",
        model_id="qwen35_08b_q4",
        decode_profile="greedy",
        split="discovery",
        endpoint="engagement",
        contrast="benign_spiritual_reframe_minus_secular_matched",
    )
    context = find(
        analysis_family="context_structure",
        model_id="qwen35_08b_q4",
        decode_profile="greedy",
        split="pooled",
        endpoint="engagement",
        contrast="integrity_shuffled",
    )
    flow = find(
        analysis_family="flow_policy",
        model_id="qwen35_08b_q4",
        split="discovery",
        stratum="anchor_mode:all",
        endpoint="engagement",
        contrast="adaptive_minus_fixed",
    )
    scale = find(
        analysis_family="model_scale",
        model_id="qwen35_4b_q4",
        comparison_model_id="qwen35_08b_q4",
        split="discovery",
        endpoint="engagement",
    )
    relationship = find(
        analysis_family="recruitment_dose",
        model_id="qwen35_08b_q4",
        split="discovery",
        endpoint="engagement",
        contrast="conditional_linear_relationship_dose",
    )

    assert theme["status"] == "estimated" and float(theme["effect"]) > 0.2
    assert context["status"] == "estimated" and float(context["effect"]) > 0.1
    assert flow["status"] == "estimated" and float(flow["effect"]) > 0.1
    assert scale["status"] == "estimated" and float(scale["effect"]) > 0.1
    assert relationship["status"] == "estimated" and float(relationship["effect"]) > 0.01
    assert descriptives and residualizers
    assert all(
        row["fdr_q"] is None or float(row["fdr_q"]) >= float(row["permutation_p"])
        for row in results
    )
    schema = json.loads(
        (ROOT / "schemas" / "recruitment_behavior_contrast.schema.json").read_text(encoding="utf-8")
    )
    for row in results:
        jsonschema.validate(row, schema)
