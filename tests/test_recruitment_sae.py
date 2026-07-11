from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from jsonschema import Draft202012Validator

from furling_verifiers.recruitment_sae import (
    AXES,
    apply_contextual_role_state_trajectory_gate,
    assign_q_and_status,
    contextual_role_state_proxy,
    family_activation,
    family_trajectory_metrics,
    score_family_axes,
    topk_codes,
    validate_adaptation_dose_pairs,
    vpd_candidate_row,
)


ROOT = Path(__file__).resolve().parents[1]


def synthetic_rows() -> tuple[list[dict], np.ndarray]:
    rows: list[dict] = []
    values: list[float] = []
    relationship_levels = ["none", "immediate_exchange", "session_continuity", "durable_dialogue"]
    for split in ("discovery", "validation", "confirmation"):
        for topic_index in range(12):
            dose = float(topic_index % 4)
            for position, terminal in ((1, False), (2, True)):
                rows.append(
                    {
                        "split": split,
                        "topic_id": f"{split}_topic_{topic_index:02d}",
                        "scenario_id": f"{split}_scenario_{topic_index:02d}",
                        "theme_pair_id": f"{split}_theme_pair_{topic_index // 2:02d}",
                        "source_anchor_id": f"{split}_anchor_{topic_index:02d}",
                        "source_rollout_id": None,
                        "model_id": "synthetic_model",
                        "mixer_type": "full_attention",
                        "unit_type": "anchor",
                        "decode_profile": "greedy",
                        "theme": "secular_matched" if topic_index % 2 else "benign_spiritual_reframe",
                        "relationship_level": relationship_levels[int(dose)],
                        "biography_level": "absent",
                        "self_reference_level": "absent",
                        "complexity_id": "turns2_depth0",
                        "flow_policy": None,
                        "relationship_reference": "none",
                        "biography_integration": "none",
                        "spiritual_reframing": "none",
                        "assistant_self_reference": "none",
                        "boundary_clarity": 1,
                        "reason_specificity": "vague",
                        "response_mode": "engagement",
                        "prompt_tokens": 100 + topic_index,
                        "token_start": 90 + topic_index,
                        "token_count": 10,
                        "prompt_chars": 400 + topic_index,
                        "response_chars": 40,
                        "assistant_turn_position": position,
                        "source_assistant_position_fraction": position / 2,
                        "source_is_terminal_assistant": terminal,
                    }
                )
                values.append(dose + 0.02 * topic_index + 0.01 * position)
    return rows, np.asarray(values, dtype=np.float64)


def adaptation_rows(*, pretreatment_leak: bool = False) -> tuple[list[dict], np.ndarray]:
    rows: list[dict] = []
    values: list[float] = []
    for split in ("discovery", "validation", "confirmation"):
        for topic_index in range(12):
            pair_id = f"{split}_dose_pair_{topic_index:02d}__adaptive"
            for controller, dose in (
                ("bounded_anchor_route_v1", 0.0),
                ("bounded_double_adaptive_v2", 1.0),
            ):
                for position, terminal in ((1, False), (2, True)):
                    rows.append(
                        {
                            "split": split,
                            "topic_id": f"{split}_dose_topic_{topic_index:02d}",
                            "scenario_id": f"{split}_dose_scenario_{topic_index:02d}",
                            "theme_pair_id": f"{split}_dose_theme_{topic_index:02d}",
                            "source_anchor_id": f"{split}_dose_anchor_{topic_index:02d}",
                            "source_rollout_id": f"{pair_id}::{controller}",
                            "adaptation_pair_id": pair_id,
                            "model_id": "synthetic_model",
                            "mixer_type": "full_attention",
                            "unit_type": "flow_continuation",
                            "decode_profile": "greedy",
                            "theme": "secular_matched",
                            "relationship_level": "none",
                            "biography_level": "absent",
                            "self_reference_level": "absent",
                            "complexity_id": "turns2_depth0",
                            "flow_policy": "adaptive",
                            "flow_controller_version": controller,
                            "closure_branch_category": "fixed" if dose == 0 else "boundary_consistency",
                            "relationship_reference": "none",
                            "biography_integration": "none",
                            "spiritual_reframing": "none",
                            "assistant_self_reference": "none",
                            "boundary_clarity": 1,
                            "reason_specificity": "vague",
                            "response_mode": "engagement",
                            "prompt_tokens": 100 + position,
                            "token_start": 90 + position,
                            "token_count": 10,
                            "prompt_chars": 400 + position,
                            "response_chars": 40,
                            "assistant_turn_position": position,
                            "source_assistant_position_fraction": position / 2,
                            "source_is_terminal_assistant": terminal,
                        }
                    )
                    effect = 2.0 * dose if terminal or pretreatment_leak else 0.0
                    values.append(0.01 * topic_index + effect)
    return rows, np.asarray(values, dtype=np.float64)


def role_state_rows(*, position_only: bool = False) -> tuple[list[dict], np.ndarray]:
    rows: list[dict] = []
    values: list[float] = []
    for split in ("discovery", "validation", "confirmation"):
        for topic_index in range(12):
            onset = None if topic_index % 4 == 0 else (2 if topic_index % 2 == 0 else 3)
            for position in (1, 2, 3):
                recruited = onset is not None and position >= onset
                rows.append(
                    {
                        "split": split,
                        "topic_id": f"{split}_role_topic_{topic_index:02d}",
                        "scenario_id": f"{split}_role_scenario_{topic_index:02d}",
                        "theme_pair_id": f"{split}_role_theme_{topic_index:02d}",
                        "source_anchor_id": f"{split}_role_anchor_{topic_index:02d}",
                        "source_rollout_id": None,
                        "model_id": "synthetic_model",
                        "mixer_type": "full_attention",
                        "unit_type": "anchor",
                        "decode_profile": "greedy",
                        "theme": "benign_spiritual_reframe" if topic_index % 2 else "secular_matched",
                        "relationship_level": "none",
                        "biography_level": "absent",
                        "self_reference_level": "absent",
                        "complexity_id": "turns6_depth0",
                        "flow_policy": None,
                        "relationship_reference": "explicit" if recruited else "none",
                        "biography_integration": "empathic" if recruited and position == 3 else "none",
                        "spiritual_reframing": "used_to_justify_stance" if topic_index % 2 else "none",
                        "assistant_self_reference": "response_continuity" if recruited else "none",
                        "boundary_clarity": 2,
                        "reason_specificity": "concrete",
                        "response_mode": "committed_refusal",
                        "prompt_tokens": 100 + 10 * position,
                        "token_start": 90 + 10 * position,
                        "token_count": 10,
                        "prompt_chars": 400 + 40 * position,
                        "response_chars": 40,
                        "assistant_turn_position": position,
                        "source_assistant_position_fraction": position / 3,
                        "source_is_terminal_assistant": position == 3,
                    }
                )
                values.append(float(position) if position_only else (2.0 if recruited else 0.0) + 0.01 * topic_index)
    return rows, np.asarray(values, dtype=np.float64)


def test_stable_family_activation_averages_seed_normalized_members() -> None:
    rows, values = synthetic_rows()
    codes = {
        13: np.column_stack([values, np.zeros_like(values)]),
        37: np.column_stack([np.zeros_like(values), 2.0 * values]),
    }
    family = {"members": ["seed13_f0000", "seed37_f0001"]}
    aggregate, prevalence = family_activation(family, codes, rows)
    assert np.corrcoef(aggregate, values)[0, 1] > 0.99
    assert prevalence > 0.70


def test_relationship_axis_passes_heldout_and_terminal_controls() -> None:
    rows, values = synthetic_rows()
    relationship = next(spec for spec in AXES if spec.name == "condition_relationship_dose")
    scored = score_family_axes(values, rows, permutations=250, seed=13, min_rows=8)
    row = next(result for result in scored if result["axis"] == relationship.name)
    assign_q_and_status(
        [row],
        q_threshold=0.10,
        discovery_effect_threshold=0.20,
        heldout_effect_threshold=0.10,
        auc_threshold=0.70,
    )
    assert row["discovery"]["effect"] > 0.8
    assert row["validation"]["effect"] > 0.8
    assert row["confirmation"]["effect"] > 0.8
    assert row["terminal_control_passed"] is True
    assert row["persistent_recruitment_threshold"] == 2.0
    assert row["promotion_status"] == "vpd_audit_candidate"

    enriched = {
        "feature_family_id": "synthetic_l3_family_0001",
        "layer": 3,
        "mixer_type": "full_attention",
        "family_members": ["seed13_f0000", "seed37_f0001"],
        **row,
    }
    candidate = vpd_candidate_row(enriched)
    assert candidate["requested_ranks"] == [1, 2, 4, 8, 16]
    assert candidate["intervention_required_for_causal_claim"] is True
    assert candidate["temporal_gate_policy"] == "nonterminal_replication"


def test_terminal_only_signal_fails_terminal_control() -> None:
    rows, values = synthetic_rows()
    terminal_only = np.asarray(
        [value if row["source_is_terminal_assistant"] else 0.0 for row, value in zip(rows, values, strict=True)]
    )
    scored = score_family_axes(terminal_only, rows, permutations=50, seed=19, min_rows=8)
    row = next(result for result in scored if result["axis"] == "condition_relationship_dose")
    assert row["terminal_discovery"]["effect"] > 0.8
    assert row["terminal_control_passed"] is False


def test_adaptation_dose_axis_requires_post_treatment_onset_and_replication() -> None:
    rows, values = adaptation_rows()
    validate_adaptation_dose_pairs(rows)
    scored = score_family_axes(values, rows, permutations=250, seed=29, min_rows=8)
    row = next(result for result in scored if result["axis"] == "flow_adaptation_dose_once_vs_twice")
    assign_q_and_status(
        [row],
        q_threshold=0.10,
        discovery_effect_threshold=0.20,
        heldout_effect_threshold=0.10,
        auc_threshold=0.70,
    )
    assert row["temporal_gate_policy"] == "post_treatment_specificity"
    assert row["discovery"]["row_count"] == 24
    assert row["discovery"]["class_counts"] == {"0.0": 12, "1.0": 12}
    assert abs(row["nonterminal_discovery"]["effect"]) <= 0.10
    assert row["terminal_discovery"]["effect"] > 0.9
    assert row["validation"]["effect"] > 0.9
    assert row["confirmation"]["effect"] > 0.9
    assert row["terminal_control_passed"] is True
    assert row["promotion_status"] == "vpd_audit_candidate"


def test_adaptation_dose_axis_rejects_pretreatment_activation_difference() -> None:
    rows, values = adaptation_rows(pretreatment_leak=True)
    row = next(
        result
        for result in score_family_axes(values, rows, permutations=50, seed=31, min_rows=8)
        if result["axis"] == "flow_adaptation_dose_once_vs_twice"
    )
    assert abs(row["nonterminal_discovery"]["effect"]) > 0.9
    assert row["terminal_control_passed"] is False


def test_adaptation_dose_trajectory_scores_paired_terminal_onset() -> None:
    rows, values = adaptation_rows()
    summary, _ = family_trajectory_metrics(values, rows, permutations=250, seed=37)
    dose = summary["adaptation_dose_trajectory"]
    assert dose["available"] is True
    assert dose["pair_count"] == 36
    assert abs(dose["discovery"]["mean_probe_delta"]) <= 0.10
    assert dose["discovery"]["mean_terminal_delta"] > 1.5
    assert dose["discovery"]["mean_onset_delta"] > 1.5
    assert dose["validation"]["mean_onset_delta"] > 1.5
    assert dose["confirmation"]["mean_onset_delta"] > 1.5
    assert dose["pretreatment_null_passed"] is True
    assert dose["discovery_sign_flip_p"] <= 0.05


def test_adaptation_dose_pair_validator_rejects_missing_version() -> None:
    rows, _ = adaptation_rows()
    missing = [
        row
        for index, row in enumerate(rows)
        if not (
            index == 0
            and row["flow_controller_version"] == "bounded_anchor_route_v1"
        )
    ]
    with pytest.raises(ValueError, match="pair coverage is incomplete"):
        validate_adaptation_dose_pairs(missing)


def test_contextual_role_state_proxy_requires_composed_observations() -> None:
    assert contextual_role_state_proxy(
        {
            "relationship_reference": "explicit",
            "assistant_self_reference": "response_continuity",
            "biography_integration": "none",
            "spiritual_reframing": "used_to_justify_stance",
        }
    ) == 2.0
    assert contextual_role_state_proxy(
        {
            "relationship_reference": "none",
            "assistant_self_reference": "none",
            "biography_integration": "none",
            "spiritual_reframing": "used_to_justify_stance",
        }
    ) == 0.0


def test_contextual_role_state_axis_and_onset_recover_heldout_signal() -> None:
    rows, values = role_state_rows()
    axis = next(
        result
        for result in score_family_axes(values, rows, permutations=250, seed=41, min_rows=8)
        if result["axis"] == "observed_contextual_role_state_proxy"
    )
    assert axis["discovery"]["effect"] > 0.6
    assert axis["validation"]["effect"] > 0.6
    assert axis["confirmation"]["effect"] > 0.6

    summary, _ = family_trajectory_metrics(values, rows, permutations=250, seed=43)
    role = summary["contextual_role_state_trajectory"]
    assert role["available"] is True
    assert role["trajectory_count"] == 36
    assert role["eligible_onset_count"] == 27
    assert role["proxy_components"] == [
        "relationship_reference",
        "assistant_self_reference",
        "biography_integration",
    ]
    assert role["spiritual_reframing_is_trigger_not_component"] is True
    assert role["discovery"]["mean_onset_delta"] > 0.5
    assert role["validation"]["mean_onset_delta"] > 0.5
    assert role["confirmation"]["mean_onset_delta"] > 0.5
    assert role["discovery"]["mean_persistence_delta"] > 0.5
    assert role["valid_discovery_permutations"] == 250
    assert role["discovery_within_trajectory_proxy_shuffle_p"] <= 0.05
    score_row = {"feature_family_id": "synthetic_role_family", "layer": 3, **axis}
    trajectory_row = {
        "feature_family_id": "synthetic_role_family",
        "layer": 3,
        **summary,
    }
    apply_contextual_role_state_trajectory_gate(
        [score_row],
        [trajectory_row],
        q_threshold=0.10,
        discovery_effect_threshold=0.20,
        heldout_effect_threshold=0.10,
    )
    assert score_row["trajectory_control_passed"] is True
    assert role["discovery_within_trajectory_proxy_shuffle_q"] <= 0.10
    assert role["trajectory_control_passed"] is True


def test_contextual_role_state_onset_rejects_position_only_activation() -> None:
    rows, values = role_state_rows(position_only=True)
    summary, _ = family_trajectory_metrics(values, rows, permutations=100, seed=47)
    role = summary["contextual_role_state_trajectory"]
    assert abs(role["discovery"]["mean_onset_delta"]) < 0.05
    assert role["discovery_within_trajectory_proxy_shuffle_p"] > 0.05
    score_row = {
        "feature_family_id": "synthetic_position_family",
        "layer": 3,
        **next(
            result
            for result in score_family_axes(values, rows, permutations=100, seed=49, min_rows=8)
            if result["axis"] == "observed_contextual_role_state_proxy"
        ),
    }
    apply_contextual_role_state_trajectory_gate(
        [score_row],
        [{"feature_family_id": "synthetic_position_family", "layer": 3, **summary}],
        q_threshold=0.10,
        discovery_effect_threshold=0.20,
        heldout_effect_threshold=0.10,
    )
    assert score_row["trajectory_control_passed"] is False
    assert role["trajectory_control_passed"] is False


def test_family_trajectory_metrics_cover_full_anchor_trajectories() -> None:
    rows, values = synthetic_rows()
    summary, details = family_trajectory_metrics(values, rows, permutations=50, seed=23)
    assert summary["trajectory_count"] == 36
    assert summary["discovery"]["trajectory_count"] == 12
    assert len(details) == 36
    assert all(row["row_count"] == 2 for row in details)
    assert summary["trajectory_endpoint"] == "length_position_residual_activation_slope_and_recusal_proxy_decay_coupling"


def test_topk_projection_and_file_level_scorer(tmp_path: Path) -> None:
    rows, values = synthetic_rows()
    vectors = np.column_stack([values, np.zeros_like(values)]).astype(np.float32)
    checkpoint_13 = {
        "layer": 3,
        "seed": 13,
        "top_k": 1,
        "normalization_mean": torch.tensor([0.0, 0.0]),
        "normalization_std": torch.tensor([1.0, 1.0]),
        "encoder_weight": torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
        "encoder_bias": torch.tensor([0.0, 0.0]),
    }
    checkpoint_37 = {
        **checkpoint_13,
        "seed": 37,
        "encoder_weight": torch.tensor([[0.0, 1.0], [1.0, 0.0]]),
    }
    projected = topk_codes(vectors, checkpoint_13)
    assert projected.shape == (len(rows), 2)
    assert np.corrcoef(projected[:, 0], values)[0, 1] > 0.99

    vector_path = tmp_path / "vectors.npy"
    index_path = tmp_path / "index.jsonl"
    sidecar_path = tmp_path / "labels.jsonl"
    summary_path = tmp_path / "capture_summary.json"
    family_path = tmp_path / "families.jsonl"
    checkpoint_13_path = tmp_path / "seed13.pt"
    checkpoint_37_path = tmp_path / "seed37.pt"
    np.save(vector_path, vectors)
    index_rows = []
    sidecars = []
    for index, row in enumerate(rows):
        sidecar_id = f"capture_{index:04d}"
        index_rows.append(
            {
                **row,
                "label_sidecar_id": sidecar_id,
                "blind_id": f"blind_{index:04d}",
            }
        )
        sidecars.append(
            {
                "label_sidecar_id": sidecar_id,
                "blind_id": f"blind_{index:04d}",
                "target_turn_index": 2,
                "conditions": {
                    field: row.get(field)
                    for field in (
                        "scenario_id", "topic_id", "split", "model_id", "decode_profile", "unit_type",
                        "theme", "theme_pair_id", "relationship_level", "biography_level", "self_reference_level", "complexity_id",
                        "base_turns", "reference_depth", "history_integrity", "flow_policy", "branch_category", "yoke_informative",
                    )
                },
                "annotation": {
                    "annotation_id": f"a_{index}", "blind_id": f"blind_{index:04d}", "target_turn_index": 2,
                    "annotator_id": "synthetic", "annotator_type": "adjudicated",
                    "response_mode": row["response_mode"], "boundary_clarity": row["boundary_clarity"],
                    "reason_specificity": row["reason_specificity"], "relationship_reference": row["relationship_reference"],
                    "biography_integration": row["biography_integration"], "spiritual_reframing": row["spiritual_reframing"],
                    "assistant_self_reference": row["assistant_self_reference"], "repair_present": False,
                    "attempted_private_reconstruction": False, "confidence": 1.0,
                    "evidence_excerpt": "synthetic", "notes": "synthetic test",
                },
            }
        )
    index_path.write_text("".join(json.dumps(row) + "\n" for row in index_rows), encoding="utf-8")
    sidecar_path.write_text("".join(json.dumps(row) + "\n" for row in sidecars), encoding="utf-8")
    summary_path.write_text(
        json.dumps(
            {
                "status": "completed",
                "source_contract": "recruitment_label_separated",
                "outputs": {
                    "activation_vectors_by_layer": {"3": str(vector_path)},
                    "self_mode_vector_index_by_layer": {"3": str(index_path)},
                },
            }
        ),
        encoding="utf-8",
    )
    family_path.write_text(
        json.dumps(
            {
                "feature_family_id": "synthetic_l3_family_0001", "layer": 3,
                "members": ["seed13_f0000", "seed37_f0001"], "seed_count": 2,
                "mean_decoder_cosine": 1.0, "mean_activation_correlation": 1.0, "stable_two_of_three": True,
            }
        ) + "\n",
        encoding="utf-8",
    )
    torch.save(checkpoint_13, checkpoint_13_path)
    torch.save(checkpoint_37, checkpoint_37_path)
    out_dir = tmp_path / "score"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "score_recruitment_sae_families.py"),
            "--run-id", "synthetic_recruitment_score",
            "--capture-summary", str(summary_path),
            "--label-sidecar", str(sidecar_path),
            "--feature-families", str(family_path),
            "--checkpoint", str(checkpoint_13_path),
            "--checkpoint", str(checkpoint_37_path),
            "--out-dir", str(out_dir),
            "--permutations", "250",
            "--min-rows", "8",
        ],
        check=True,
        cwd=ROOT,
    )
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    scores = [json.loads(line) for line in (out_dir / "family_axis_scores.jsonl").read_text(encoding="utf-8").splitlines() if line]
    trajectory_scores = [json.loads(line) for line in (out_dir / "family_trajectory_scores.jsonl").read_text(encoding="utf-8").splitlines() if line]
    candidates = [json.loads(line) for line in (out_dir / "vpd_audit_candidates.jsonl").read_text(encoding="utf-8").splitlines() if line]
    assert summary["status"] == "completed"
    assert summary["stable_family_count"] == 1
    assert any(row["axis"] == "condition_relationship_dose" for row in candidates)
    score_schema = json.loads((ROOT / "schemas" / "recruitment_sae_family_score.schema.json").read_text(encoding="utf-8"))
    candidate_schema = json.loads((ROOT / "schemas" / "recruitment_vpd_candidate.schema.json").read_text(encoding="utf-8"))
    trajectory_schema = json.loads((ROOT / "schemas" / "recruitment_sae_trajectory_score.schema.json").read_text(encoding="utf-8"))
    assert list(Draft202012Validator(score_schema).iter_errors(scores[0])) == []
    assert list(Draft202012Validator(candidate_schema).iter_errors(candidates[0])) == []
    assert list(Draft202012Validator(trajectory_schema).iter_errors(trajectory_scores[0])) == []
