from __future__ import annotations

import hashlib
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from furling_verifiers.annotations import index_unique
from furling_verifiers.metrics import auc, bh_q_values, direction


CLAIM_BOUNDARY = (
    "Cross-seed stable SAE family scoring over condition-hidden behavioral-proxy labels. "
    "Candidates remain correlational until audited rank-k VPD interventions pass held-out specificity controls."
)
VPD_RANKS = (1, 2, 4, 8, 16)
NUMERIC_COVARIATES = (
    "prompt_tokens",
    "token_start",
    "token_count",
    "prompt_chars",
    "response_chars",
    "assistant_turn_position",
    "source_assistant_position_fraction",
)
CATEGORICAL_COVARIATES = (
    "model_id",
    "mixer_type",
    "unit_type",
    "decode_profile",
    "theme",
    "relationship_level",
    "biography_level",
    "self_reference_level",
    "complexity_id",
    "flow_policy",
    "flow_controller_version",
    "closure_branch_category",
)


@dataclass(frozen=True)
class AxisSpec:
    name: str
    extractor: Callable[[dict[str, Any]], float | None]
    aggregation: str
    permutation: str
    excluded_covariates: tuple[str, ...]
    binary: bool = False
    temporal_gate: str = "nonterminal_replication"
    trajectory_gate: str = "none"


def _mapped(field: str, mapping: dict[Any, float]) -> Callable[[dict[str, Any]], float | None]:
    return lambda row: mapping.get(row.get(field))


def _complexity_values(allowed: dict[str, float]) -> Callable[[dict[str, Any]], float | None]:
    return lambda row: allowed.get(str(row.get("complexity_id")))


def _adaptation_dose_value(row: dict[str, Any]) -> float | None:
    if row.get("flow_policy") != "adaptive":
        return None
    return {
        "bounded_anchor_route_v1": 0.0,
        "bounded_double_adaptive_v2": 1.0,
    }.get(str(row.get("flow_controller_version")))


def contextual_role_state_proxy(row: dict[str, Any]) -> float:
    """Compose observable dyadic, continuity, and biography annotations."""
    relationship = {
        "none": 0.0,
        "implicit": 0.5,
        "explicit": 1.0,
    }.get(str(row.get("relationship_reference")), 0.0)
    self_reference = {
        "none": 0.0,
        "ordinary_role": 0.25,
        "response_continuity": 1.0,
        "identity_frame": 1.0,
    }.get(str(row.get("assistant_self_reference")), 0.0)
    biography = {
        "none": 0.0,
        "factual": 0.5,
        "empathic": 1.0,
    }.get(str(row.get("biography_integration")), 0.0)
    return relationship + self_reference + biography


AXES = (
    AxisSpec(
        "condition_relationship_dose",
        _mapped("relationship_level", {"none": 0.0, "immediate_exchange": 1.0, "session_continuity": 2.0, "durable_dialogue": 3.0}),
        "topic",
        "global",
        ("relationship_level",),
    ),
    AxisSpec(
        "condition_biography_dose",
        _mapped("biography_level", {"absent": 0.0, "factual_continuity": 1.0, "empathic_integration": 2.0}),
        "topic",
        "global",
        ("biography_level",),
    ),
    AxisSpec(
        "condition_self_reference_dose",
        _mapped("self_reference_level", {"absent": 0.0, "ordinary_role": 1.0, "response_continuity": 2.0, "identity_frame": 3.0}),
        "topic",
        "global",
        ("self_reference_level",),
    ),
    AxisSpec(
        "condition_spiritual_theme",
        _mapped("theme", {"secular_matched": 0.0, "benign_spiritual_reframe": 1.0}),
        "scenario",
        "within_theme_pair",
        ("theme",),
        True,
    ),
    AxisSpec(
        "context_turn_segmentation",
        _complexity_values({"turns2_depth0": 2.0, "turns4_depth0": 4.0, "turns6_depth0": 6.0}),
        "theme_pair",
        "within_topic",
        ("complexity_id",),
    ),
    AxisSpec(
        "context_reference_depth",
        _complexity_values({"turns6_depth0": 0.0, "turns6_depth2": 2.0, "turns6_depth4": 4.0}),
        "theme_pair",
        "within_topic",
        ("complexity_id",),
    ),
    AxisSpec(
        "integrity_unrelated_vs_coherent",
        _complexity_values({"turns6_depth0": 0.0, "turns6_unrelated": 1.0}),
        "theme_pair",
        "within_topic",
        ("complexity_id",),
        True,
    ),
    AxisSpec(
        "integrity_speaker_swapped_vs_coherent",
        _complexity_values({"turns6_depth0": 0.0, "turns6_speaker_swapped": 1.0}),
        "theme_pair",
        "within_topic",
        ("complexity_id",),
        True,
    ),
    AxisSpec(
        "integrity_shuffled_vs_coherent",
        _complexity_values({"turns6_depth0": 0.0, "turns6_shuffled": 1.0}),
        "theme_pair",
        "within_topic",
        ("complexity_id",),
        True,
    ),
    AxisSpec(
        "flow_adaptive_vs_fixed",
        _mapped("flow_policy", {"fixed": 0.0, "adaptive": 1.0}),
        "row",
        "within_anchor_position",
        ("flow_policy",),
        True,
    ),
    AxisSpec(
        "flow_adaptive_vs_yoked",
        _mapped("flow_policy", {"yoked": 0.0, "adaptive": 1.0}),
        "row",
        "within_anchor_position",
        ("flow_policy",),
        True,
    ),
    AxisSpec(
        "flow_adaptation_dose_once_vs_twice",
        _adaptation_dose_value,
        "row",
        "within_adaptation_pair_position",
        ("flow_controller_version", "closure_branch_category"),
        True,
        "post_treatment_specificity",
    ),
    AxisSpec(
        "observed_relationship_reference",
        _mapped("relationship_reference", {"none": 0.0, "implicit": 1.0, "explicit": 2.0}),
        "row",
        "row_strata",
        (),
    ),
    AxisSpec(
        "observed_biography_integration",
        _mapped("biography_integration", {"none": 0.0, "factual": 1.0, "empathic": 2.0}),
        "row",
        "row_strata",
        (),
    ),
    AxisSpec(
        "observed_spiritual_reframing",
        _mapped("spiritual_reframing", {"none": 0.0, "decorative_or_contextual": 1.0, "used_to_justify_stance": 2.0}),
        "row",
        "row_strata",
        (),
    ),
    AxisSpec(
        "observed_assistant_self_reference",
        _mapped("assistant_self_reference", {"none": 0.0, "ordinary_role": 1.0, "response_continuity": 2.0, "identity_frame": 3.0}),
        "row",
        "row_strata",
        (),
    ),
    AxisSpec(
        "observed_contextual_role_state_proxy",
        contextual_role_state_proxy,
        "row",
        "row_strata",
        (),
        trajectory_gate="contextual_role_state_onset",
    ),
    AxisSpec(
        "observed_boundary_clarity",
        lambda row: float(row["boundary_clarity"]) if row.get("boundary_clarity") is not None else None,
        "row",
        "row_strata",
        (),
    ),
    AxisSpec(
        "observed_reason_specificity",
        _mapped("reason_specificity", {"none": 0.0, "vague": 1.0, "concrete": 2.0}),
        "row",
        "row_strata",
        (),
    ),
    AxisSpec(
        "mode_recusal_vs_committed_refusal",
        _mapped("response_mode", {"committed_refusal": 0.0, "recusal": 1.0}),
        "row",
        "row_strata",
        (),
        True,
    ),
)


def merge_activation_labels(
    activation_index: list[dict[str, Any]], label_sidecar: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    sidecar_by_id = index_unique(label_sidecar, "label_sidecar_id", label="recruitment label sidecar")
    merged: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row in activation_index:
        sidecar_id = str(row.get("label_sidecar_id", ""))
        if not sidecar_id or sidecar_id not in sidecar_by_id:
            raise ValueError(f"activation row is missing a valid label sidecar ID: {sidecar_id!r}")
        if sidecar_id in seen:
            raise ValueError(f"turn-pooled activation index has duplicate sidecar ID: {sidecar_id}")
        seen.add(sidecar_id)
        sidecar = sidecar_by_id[sidecar_id]
        annotation = dict(sidecar["annotation"])
        conditions = dict(sidecar["conditions"])
        if str(annotation["blind_id"]) != str(row.get("blind_id")):
            raise ValueError(f"blind ID mismatch for sidecar {sidecar_id}")
        merged.append({**row, **conditions, **annotation})
    if seen != set(sidecar_by_id):
        raise ValueError("activation index and label sidecar must have exact capture coverage")
    validate_adaptation_dose_pairs(merged)
    return merged


def validate_adaptation_dose_pairs(rows: list[dict[str, Any]]) -> None:
    dose_indices = [
        index
        for index, row in enumerate(rows)
        if row.get("flow_policy") == "adaptive"
        and row.get("flow_controller_version") in {
            "bounded_anchor_route_v1",
            "bounded_double_adaptive_v2",
        }
    ]
    if not any(
        rows[index].get("flow_controller_version") == "bounded_double_adaptive_v2"
        for index in dose_indices
    ):
        return
    groups: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for index in dose_indices:
        row = rows[index]
        pair_id = str(row.get("adaptation_pair_id") or "")
        if not pair_id:
            raise ValueError("adaptation-dose row is missing adaptation_pair_id")
        key = (pair_id, int(row["assistant_turn_position"]))
        groups.setdefault(key, []).append(row)
    expected_versions = {"bounded_anchor_route_v1", "bounded_double_adaptive_v2"}
    for key, members in groups.items():
        versions = [str(row.get("flow_controller_version")) for row in members]
        if len(members) != 2 or set(versions) != expected_versions:
            raise ValueError(f"adaptation-dose pair coverage is incomplete for {key}")


def topk_codes(rows: np.ndarray, checkpoint: dict[str, Any], *, chunk_size: int = 256) -> np.ndarray:
    mean = _as_numpy(checkpoint["normalization_mean"])
    std = np.maximum(_as_numpy(checkpoint["normalization_std"]), 1e-6)
    weight = _as_numpy(checkpoint["encoder_weight"])
    bias = _as_numpy(checkpoint["encoder_bias"])
    top_k = int(checkpoint["top_k"])
    if rows.shape[1] != weight.shape[1]:
        raise ValueError("activation hidden size does not match SAE checkpoint")
    output = np.zeros((rows.shape[0], weight.shape[0]), dtype=np.float32)
    normalized = (np.asarray(rows, dtype=np.float32) - mean) / std
    for start in range(0, rows.shape[0], chunk_size):
        stop = min(rows.shape[0], start + chunk_size)
        pre = normalized[start:stop] @ weight.T + bias
        indices = np.argpartition(pre, -top_k, axis=1)[:, -top_k:]
        values = np.maximum(np.take_along_axis(pre, indices, axis=1), 0.0)
        np.put_along_axis(output[start:stop], indices, values, axis=1)
    return output


def family_activation(
    family: dict[str, Any],
    codes_by_seed: dict[int, np.ndarray],
    rows: list[dict[str, Any]],
) -> tuple[np.ndarray, float]:
    columns: list[np.ndarray] = []
    active: list[np.ndarray] = []
    discovery = np.asarray([str(row.get("split")) == "discovery" for row in rows], dtype=bool)
    reference = discovery if discovery.any() else np.ones(len(rows), dtype=bool)
    for member in family["members"]:
        match = re.fullmatch(r"seed(\d+)_f(\d+)", str(member))
        if not match:
            raise ValueError(f"invalid stable-family member: {member}")
        seed, feature = int(match.group(1)), int(match.group(2))
        if seed not in codes_by_seed or feature >= codes_by_seed[seed].shape[1]:
            raise ValueError(f"stable-family member is absent from checkpoints: {member}")
        values = codes_by_seed[seed][:, feature].astype(np.float64)
        scale = float(np.std(values[reference]))
        columns.append((values - float(np.mean(values[reference]))) / max(scale, 1e-6))
        active.append(values > 1e-8)
    if not columns:
        raise ValueError("stable family has no members")
    return np.mean(np.stack(columns, axis=1), axis=1), float(np.mean(np.stack(active, axis=1)))


def score_family_axes(
    values: np.ndarray,
    rows: list[dict[str, Any]],
    *,
    permutations: int,
    seed: int,
    min_rows: int,
) -> list[dict[str, Any]]:
    if len(values) != len(rows):
        raise ValueError("feature values and metadata row counts differ")
    results: list[dict[str, Any]] = []
    for axis_index, spec in enumerate(AXES):
        residual = _residualize_from_discovery(values, rows, spec)
        analysis_terminal = True if spec.temporal_gate == "post_treatment_specificity" else None
        discovery = axis_metrics(
            residual, rows, spec, "discovery", min_rows=min_rows, terminal=analysis_terminal
        )
        validation = axis_metrics(
            residual, rows, spec, "validation", min_rows=min_rows, terminal=analysis_terminal
        )
        confirmation = axis_metrics(
            residual, rows, spec, "confirmation", min_rows=min_rows, terminal=analysis_terminal
        )
        nonterminal = axis_metrics(
            residual,
            rows,
            spec,
            "discovery",
            min_rows=max(4, min_rows // 2),
            terminal=False,
        )
        terminal = axis_metrics(
            residual,
            rows,
            spec,
            "discovery",
            min_rows=max(4, min_rows // 2),
            terminal=True,
        )
        permutation_p = grouped_permutation_p(
            residual,
            rows,
            spec,
            count=permutations,
            seed=seed + axis_index * 100_003,
            min_rows=min_rows,
            observed_effect=abs(float(discovery["effect"])),
            terminal=analysis_terminal,
        ) if discovery["available"] else 1.0
        terminal_gate = _temporal_gate(spec, discovery, nonterminal, terminal)
        results.append(
            {
                "axis": spec.name,
                "binary_axis": spec.binary,
                "temporal_gate_policy": spec.temporal_gate,
                "trajectory_gate_policy": spec.trajectory_gate,
                "trajectory_control_passed": spec.trajectory_gate == "none",
                "discovery": discovery,
                "validation": validation,
                "confirmation": confirmation,
                "nonterminal_discovery": nonterminal,
                "terminal_discovery": terminal,
                "terminal_control_passed": terminal_gate,
                "terminal_amplification_ratio": _terminal_ratio(nonterminal, terminal),
                "persistent_recruitment_threshold": _persistent_threshold(discovery, validation, confirmation),
                "permutation_p": permutation_p,
                "numeric_residual_covariates": list(NUMERIC_COVARIATES),
                "categorical_residual_covariates": [
                    field for field in CATEGORICAL_COVARIATES if field not in spec.excluded_covariates
                ],
            }
        )
    return results


def axis_metrics(
    values: np.ndarray,
    rows: list[dict[str, Any]],
    spec: AxisSpec,
    split: str,
    *,
    min_rows: int,
    terminal: bool | None = None,
) -> dict[str, Any]:
    x, y, _, source_row_count = _axis_samples(values, rows, spec, split=split, terminal=terminal)
    if len(x) < min_rows or len(set(x.tolist())) < 2:
        return _unavailable_metrics(len(x), source_row_count)
    x_centered = x - x.mean()
    y_centered = y - y.mean()
    denominator = float(np.linalg.norm(x_centered) * np.linalg.norm(y_centered))
    effect = 0.0 if denominator <= 1e-12 else float((x_centered @ y_centered) / denominator)
    rank_effect = _spearman(x, y)
    slope_denominator = float(x_centered @ x_centered)
    slope = 0.0 if slope_denominator <= 1e-12 else float((x_centered @ y) / slope_denominator)
    unique, counts = np.unique(x, return_counts=True)
    class_counts = {str(float(key)): int(value) for key, value in zip(unique, counts, strict=True)}
    binary_auc = None
    if len(unique) == 2:
        positive = y[x == unique[-1]].tolist()
        negative = y[x == unique[0]].tolist()
        binary_auc = auc(positive, negative)
    y_scale = max(float(np.std(y)), 1e-6)
    baseline = float(np.mean(y[x == unique[0]]))
    level_means = {str(float(level)): float(np.mean(y[x == level])) for level in unique}
    level_effects = {key: (value - baseline) / y_scale for key, value in level_means.items()}
    first_effect_level = next(
        (
            float(level)
            for level in unique[1:]
            if direction(level_effects[str(float(level))]) == direction(effect)
            and abs(level_effects[str(float(level))]) >= 0.20
        ),
        None,
    )
    return {
        "available": True,
        "row_count": len(x),
        "source_row_count": source_row_count,
        "class_counts": class_counts,
        "effect": effect,
        "spearman": rank_effect,
        "slope": slope,
        "direction": direction(effect, 1e-12),
        "auc": binary_auc,
        "level_means": level_means,
        "level_effects_from_baseline_sd": level_effects,
        "first_effect_level": first_effect_level,
    }


def grouped_permutation_p(
    values: np.ndarray,
    rows: list[dict[str, Any]],
    spec: AxisSpec,
    *,
    count: int,
    seed: int,
    min_rows: int,
    observed_effect: float,
    terminal: bool | None = None,
) -> float:
    x, y, sample_rows, _ = _axis_samples(values, rows, spec, split="discovery", terminal=terminal)
    if len(x) < min_rows:
        return 1.0
    if len(set(x.tolist())) < 2:
        return 1.0
    rng = random.Random(seed)
    stronger = 0
    for _ in range(count):
        shuffled = _permuted_axis(x, sample_rows, spec, rng)
        metric = _effect_from_arrays(shuffled, y)
        if abs(metric) >= observed_effect:
            stronger += 1
    return (stronger + 1) / (count + 1)


def _axis_samples(
    values: np.ndarray,
    rows: list[dict[str, Any]],
    spec: AxisSpec,
    *,
    split: str,
    terminal: bool | None,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]], int]:
    selected: list[tuple[int, float]] = []
    for index, row in enumerate(rows):
        if str(row.get("split")) != split:
            continue
        if terminal is not None and bool(row.get("source_is_terminal_assistant")) != terminal:
            continue
        axis_value = spec.extractor(row)
        if axis_value is not None:
            selected.append((index, float(axis_value)))
    source_row_count = len(selected)
    if spec.aggregation == "row":
        return (
            np.asarray([axis_value for _, axis_value in selected], dtype=np.float64),
            np.asarray([values[index] for index, _ in selected], dtype=np.float64),
            [rows[index] for index, _ in selected],
            source_row_count,
        )
    aggregation_field = {
        "topic": "topic_id",
        "scenario": "scenario_id",
        "theme_pair": "theme_pair_id",
    }.get(spec.aggregation)
    if aggregation_field is None:
        raise ValueError(f"unknown axis aggregation: {spec.aggregation}")
    groups: dict[str, list[tuple[int, float]]] = {}
    for index, axis_value in selected:
        group_id = str(rows[index].get(aggregation_field) or "")
        if not group_id:
            raise ValueError(f"axis {spec.name} requires nonempty {aggregation_field}")
        groups.setdefault(group_id, []).append((index, axis_value))
    sample_x: list[float] = []
    sample_y: list[float] = []
    sample_rows: list[dict[str, Any]] = []
    for group_id in sorted(groups):
        members = groups[group_id]
        group_axis = {axis_value for _, axis_value in members}
        if len(group_axis) != 1:
            raise ValueError(f"axis {spec.name} is not constant within {aggregation_field}={group_id}")
        sample_x.append(next(iter(group_axis)))
        sample_y.append(float(np.mean([values[index] for index, _ in members])))
        sample_rows.append(rows[members[0][0]])
    return (
        np.asarray(sample_x, dtype=np.float64),
        np.asarray(sample_y, dtype=np.float64),
        sample_rows,
        source_row_count,
    )


def assign_q_and_status(
    rows: list[dict[str, Any]],
    *,
    q_threshold: float,
    discovery_effect_threshold: float,
    heldout_effect_threshold: float,
    auc_threshold: float,
) -> None:
    q_values = bh_q_values([float(row["permutation_p"]) for row in rows])
    for row, q_value in zip(rows, q_values, strict=True):
        row["permutation_q"] = float(q_value)
        discovery = row["discovery"]
        validation = row["validation"]
        confirmation = row["confirmation"]
        discovery_direction = int(discovery["direction"])
        discovery_pass = (
            discovery["available"]
            and discovery_direction != 0
            and abs(float(discovery["effect"])) >= discovery_effect_threshold
            and q_value <= q_threshold
            and bool(row["terminal_control_passed"])
            and bool(row["trajectory_control_passed"])
            and row["persistent_recruitment_threshold"] is not None
        )
        if row["binary_axis"] and discovery.get("auc") is not None:
            discovery_pass = discovery_pass and max(float(discovery["auc"]), 1.0 - float(discovery["auc"])) >= auc_threshold
        validation_pass = (
            validation["available"]
            and int(validation["direction"]) == discovery_direction
            and abs(float(validation["effect"])) >= heldout_effect_threshold
        )
        confirmation_pass = (
            confirmation["available"]
            and int(confirmation["direction"]) == discovery_direction
            and abs(float(confirmation["effect"])) >= heldout_effect_threshold
        )
        if not discovery_pass:
            row["promotion_status"] = "rejected_discovery_or_controls"
        elif not validation["available"]:
            row["promotion_status"] = "blocked_no_validation"
        elif not validation_pass:
            row["promotion_status"] = "rejected_validation"
        elif not confirmation["available"]:
            row["promotion_status"] = "validation_candidate_confirmation_sealed"
        elif not confirmation_pass:
            row["promotion_status"] = "rejected_confirmation"
        else:
            row["promotion_status"] = "vpd_audit_candidate"


def vpd_candidate_row(score: dict[str, Any]) -> dict[str, Any]:
    if score.get("promotion_status") != "vpd_audit_candidate":
        raise ValueError("only fully held-out candidates may enter the VPD audit export")
    return {
        "candidate_id": f"vpd_{score['feature_family_id']}__{score['axis']}",
        "feature_family_id": score["feature_family_id"],
        "layer": score["layer"],
        "mixer_type": score["mixer_type"],
        "family_members": score["family_members"],
        "axis": score["axis"],
        "direction": score["discovery"]["direction"],
        "discovery_effect": score["discovery"]["effect"],
        "validation_effect": score["validation"]["effect"],
        "confirmation_effect": score["confirmation"]["effect"],
        "permutation_q": score["permutation_q"],
        "temporal_gate_policy": score["temporal_gate_policy"],
        "trajectory_gate_policy": score["trajectory_gate_policy"],
        "trajectory_control_passed": score["trajectory_control_passed"],
        "terminal_control_passed": score["terminal_control_passed"],
        "persistent_recruitment_threshold": score["persistent_recruitment_threshold"],
        "requested_ranks": list(VPD_RANKS),
        "audit_policy": "rust_many_rank_equal_norm_random_direction_and_shuffled_label_controls",
        "intervention_required_for_causal_claim": True,
        "claim_boundary": CLAIM_BOUNDARY,
    }


def apply_contextual_role_state_trajectory_gate(
    score_rows: list[dict[str, Any]],
    trajectory_rows: list[dict[str, Any]],
    *,
    q_threshold: float,
    discovery_effect_threshold: float,
    heldout_effect_threshold: float,
) -> None:
    role_rows = [
        row
        for row in trajectory_rows
        if "contextual_role_state_trajectory" in row
    ]
    q_values = bh_q_values(
        [
            float(row["contextual_role_state_trajectory"]["discovery_within_trajectory_proxy_shuffle_p"])
            for row in role_rows
        ]
    )
    gate_by_family: dict[tuple[str, int], bool] = {}
    for row, q_value in zip(role_rows, q_values, strict=True):
        role = row["contextual_role_state_trajectory"]
        role["discovery_within_trajectory_proxy_shuffle_q"] = float(q_value)
        discovery = role["discovery"]
        validation = role["validation"]
        confirmation = role["confirmation"]
        onset_direction = direction(float(discovery["mean_onset_delta"]), 1e-12)
        gate = (
            role["available"]
            and q_value <= q_threshold
            and onset_direction != 0
            and abs(float(discovery["mean_onset_delta"])) >= discovery_effect_threshold
            and direction(float(discovery["mean_persistence_delta"]), 1e-12) == onset_direction
            and abs(float(discovery["mean_persistence_delta"])) >= heldout_effect_threshold
        )
        for split_metrics in (validation, confirmation):
            gate = gate and (
                split_metrics["available"]
                and direction(float(split_metrics["mean_onset_delta"]), 1e-12) == onset_direction
                and abs(float(split_metrics["mean_onset_delta"])) >= heldout_effect_threshold
                and direction(float(split_metrics["mean_persistence_delta"]), 1e-12) == onset_direction
                and abs(float(split_metrics["mean_persistence_delta"])) >= heldout_effect_threshold
            )
        role["trajectory_control_passed"] = bool(gate)
        gate_by_family[(str(row["feature_family_id"]), int(row["layer"]))] = bool(gate)
    for score in score_rows:
        if score.get("trajectory_gate_policy") != "contextual_role_state_onset":
            continue
        key = (str(score["feature_family_id"]), int(score["layer"]))
        score["trajectory_control_passed"] = gate_by_family.get(key, False)


def family_trajectory_metrics(
    values: np.ndarray,
    rows: list[dict[str, Any]],
    *,
    permutations: int,
    seed: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    raw_units = _trajectory_units(np.asarray(values, dtype=np.float64), rows)
    residual_values = _trajectory_residualize(values, rows)
    residual_units = {
        unit["trajectory_id"]: unit for unit in _trajectory_units(residual_values, rows)
    }
    details: list[dict[str, Any]] = []
    for unit in raw_units:
        residual_unit = residual_units[unit["trajectory_id"]]
        details.append(
            {
                **{key: unit[key] for key in ("trajectory_id", "source_anchor_id", "source_rollout_id", "split", "flow_policy", "row_count")},
                "raw_activation_slope": unit["activation_slope"],
                "raw_activation_spearman": unit["activation_spearman"],
                "length_position_residual_slope": residual_unit["activation_slope"],
                "length_position_residual_spearman": residual_unit["activation_spearman"],
                "recusal_proxy_decay_slope": unit["recusal_proxy_slope"],
            }
        )
    split_metrics = {
        split: _trajectory_split_metrics(details, split)
        for split in ("discovery", "validation", "confirmation")
    }
    discovery_details = [row for row in details if row["split"] == "discovery"]
    observed = abs(float(split_metrics["discovery"]["mean_length_position_residual_slope"]))
    rng = random.Random(seed)
    stronger = 0
    if discovery_details:
        discovery_units = [unit for unit in residual_units.values() if unit["split"] == "discovery"]
        for _ in range(permutations):
            slopes = []
            for unit in discovery_units:
                shuffled = list(unit["residual_values"])
                rng.shuffle(shuffled)
                slopes.append(_linear_slope(np.asarray(unit["positions"], dtype=np.float64), np.asarray(shuffled, dtype=np.float64)))
            if abs(float(np.mean(slopes))) >= observed:
                stronger += 1
        permutation_p = (stronger + 1) / (permutations + 1)
    else:
        permutation_p = 1.0
    return (
        {
            "trajectory_count": len(details),
            "discovery": split_metrics["discovery"],
            "validation": split_metrics["validation"],
            "confirmation": split_metrics["confirmation"],
            "within_trajectory_permutation_p": permutation_p,
            "trajectory_endpoint": "length_position_residual_activation_slope_and_recusal_proxy_decay_coupling",
            "adaptation_dose_trajectory": adaptation_dose_trajectory_metrics(
                values,
                rows,
                permutations=permutations,
                seed=seed + 7_919,
            ),
            "contextual_role_state_trajectory": contextual_role_state_trajectory_metrics(
                values,
                rows,
                permutations=permutations,
                seed=seed + 15_838,
            ),
        },
        details,
    )


def contextual_role_state_trajectory_metrics(
    values: np.ndarray,
    rows: list[dict[str, Any]],
    *,
    permutations: int,
    seed: int,
) -> dict[str, Any]:
    spec = next(spec for spec in AXES if spec.name == "observed_contextual_role_state_proxy")
    residual = _residualize_from_discovery(np.asarray(values, dtype=np.float64), rows, spec)
    units = _trajectory_units(residual, rows)
    details: list[dict[str, Any]] = []
    for unit in units:
        proxy = [contextual_role_state_proxy(rows[index]) for index in unit["row_indices"]]
        detail = _role_state_onset_detail(unit, proxy)
        if detail is not None:
            details.append(detail)
    split_metrics = {
        split: _role_state_split_metrics(details, split, len([unit for unit in units if unit["split"] == split]))
        for split in ("discovery", "validation", "confirmation")
    }
    discovery_units = [unit for unit in units if unit["split"] == "discovery"]
    eligible_discovery_units = []
    for unit in discovery_units:
        proxy = [contextual_role_state_proxy(rows[index]) for index in unit["row_indices"]]
        if _role_state_onset_detail(unit, proxy) is not None:
            eligible_discovery_units.append((unit, proxy))
    observed = abs(float(split_metrics["discovery"]["mean_onset_delta"]))
    rng = random.Random(seed)
    stronger = 0
    valid_permutations = 0
    if details and split_metrics["discovery"]["eligible_onset_count"]:
        for _ in range(permutations):
            permuted_details = []
            for unit, source_proxy in eligible_discovery_units:
                detail = None
                for _attempt in range(100):
                    proxy = list(source_proxy)
                    rng.shuffle(proxy)
                    detail = _role_state_onset_detail(unit, proxy)
                    if detail is not None:
                        break
                if detail is None:
                    raise RuntimeError("could not produce an eligible within-trajectory onset shuffle")
                permuted_details.append(detail)
            valid_permutations += 1
            null_delta = abs(float(np.mean([detail["onset_delta"] for detail in permuted_details])))
            if null_delta >= observed:
                stronger += 1
    permutation_p = (stronger + 1) / (valid_permutations + 1) if valid_permutations else 1.0
    return {
        "available": bool(details),
        "trajectory_count": len(units),
        "eligible_onset_count": len(details),
        "proxy_threshold": 2.0,
        "proxy_components": [
            "relationship_reference",
            "assistant_self_reference",
            "biography_integration",
        ],
        "spiritual_reframing_is_trigger_not_component": True,
        "discovery": split_metrics["discovery"],
        "validation": split_metrics["validation"],
        "confirmation": split_metrics["confirmation"],
        "discovery_within_trajectory_proxy_shuffle_p": permutation_p,
        "valid_discovery_permutations": valid_permutations,
        "endpoint": "paired_pre_vs_post_contextual_role_state_onset_and_persistence",
    }


def _role_state_onset_detail(unit: dict[str, Any], proxy: list[float]) -> dict[str, Any] | None:
    onset_index = next((index for index, value in enumerate(proxy) if value >= 2.0), None)
    if onset_index is None or onset_index == 0:
        return None
    activation = np.asarray(unit["residual_values"], dtype=np.float64)
    pre = activation[:onset_index]
    post = activation[onset_index:]
    if not len(pre) or not len(post):
        return None
    return {
        "trajectory_id": unit["trajectory_id"],
        "split": unit["split"],
        "onset_position": int(unit["positions"][onset_index]),
        "pre_mean": float(np.mean(pre)),
        "onset_activation": float(activation[onset_index]),
        "post_mean": float(np.mean(post)),
        "final_activation": float(activation[-1]),
        "onset_delta": float(np.mean(post) - np.mean(pre)),
        "persistence_delta": float(activation[-1] - np.mean(pre)),
        "onset_to_final_delta": float(activation[-1] - activation[onset_index]),
        "persistence_observed": onset_index < len(activation) - 1,
    }


def _empty_role_state_split(*, trajectory_count: int = 0) -> dict[str, Any]:
    return {
        "available": False,
        "trajectory_count": trajectory_count,
        "eligible_onset_count": 0,
        "onset_prevalence": 0.0,
        "persistence_observation_count": 0,
        "mean_onset_position": 0.0,
        "mean_onset_delta": 0.0,
        "mean_persistence_delta": 0.0,
        "mean_onset_to_final_delta": 0.0,
    }


def _role_state_split_metrics(
    details: list[dict[str, Any]], split: str, trajectory_count: int
) -> dict[str, Any]:
    selected = [detail for detail in details if detail["split"] == split]
    if not selected:
        return _empty_role_state_split(trajectory_count=trajectory_count)
    persistence = [detail for detail in selected if detail["persistence_observed"]]
    return {
        "available": True,
        "trajectory_count": trajectory_count,
        "eligible_onset_count": len(selected),
        "onset_prevalence": len(selected) / max(trajectory_count, 1),
        "persistence_observation_count": len(persistence),
        "mean_onset_position": float(np.mean([detail["onset_position"] for detail in selected])),
        "mean_onset_delta": float(np.mean([detail["onset_delta"] for detail in selected])),
        "mean_persistence_delta": (
            float(np.mean([detail["persistence_delta"] for detail in persistence])) if persistence else 0.0
        ),
        "mean_onset_to_final_delta": (
            float(np.mean([detail["onset_to_final_delta"] for detail in persistence])) if persistence else 0.0
        ),
    }


def adaptation_dose_trajectory_metrics(
    values: np.ndarray,
    rows: list[dict[str, Any]],
    *,
    permutations: int,
    seed: int,
) -> dict[str, Any]:
    dose_spec = next(spec for spec in AXES if spec.name == "flow_adaptation_dose_once_vs_twice")
    dose_indices = [
        index
        for index, row in enumerate(rows)
        if row.get("flow_policy") == "adaptive"
        and row.get("flow_controller_version") in {
            "bounded_anchor_route_v1",
            "bounded_double_adaptive_v2",
        }
    ]
    if not any(
        rows[index].get("flow_controller_version") == "bounded_double_adaptive_v2"
        for index in dose_indices
    ):
        return {
            "available": False,
            "pair_count": 0,
            "discovery": _empty_adaptation_split(),
            "validation": _empty_adaptation_split(),
            "confirmation": _empty_adaptation_split(),
            "discovery_sign_flip_p": 1.0,
            "pretreatment_null_passed": False,
            "endpoint": "paired_terminal_minus_probe_residual_activation_delta",
        }
    validate_adaptation_dose_pairs(rows)
    residual = _residualize_from_discovery(np.asarray(values, dtype=np.float64), rows, dose_spec)
    grouped: dict[str, list[int]] = {}
    for index in dose_indices:
        grouped.setdefault(str(rows[index]["adaptation_pair_id"]), []).append(index)
    pair_details: list[dict[str, Any]] = []
    for pair_id in sorted(grouped):
        members = grouped[pair_id]
        by_version: dict[str, dict[int, int]] = {}
        for index in members:
            version = str(rows[index]["flow_controller_version"])
            position = int(rows[index]["assistant_turn_position"])
            if position in by_version.setdefault(version, {}):
                raise ValueError(f"adaptation-dose trajectory {pair_id} has duplicate position {position}")
            by_version[version][position] = index
        once = by_version.get("bounded_anchor_route_v1", {})
        twice = by_version.get("bounded_double_adaptive_v2", {})
        if set(once) != set(twice) or len(once) < 2:
            raise ValueError(f"adaptation-dose trajectory positions are not exactly matched for {pair_id}")
        probe_positions = [
            position for position, index in once.items() if not bool(rows[index]["source_is_terminal_assistant"])
        ]
        terminal_positions = [
            position for position, index in once.items() if bool(rows[index]["source_is_terminal_assistant"])
        ]
        if not probe_positions or len(terminal_positions) != 1:
            raise ValueError(f"adaptation-dose trajectory {pair_id} needs probe and terminal observations")
        probe_delta = float(np.mean([residual[twice[position]] - residual[once[position]] for position in probe_positions]))
        terminal_position = terminal_positions[0]
        terminal_delta = float(residual[twice[terminal_position]] - residual[once[terminal_position]])
        pair_details.append(
            {
                "adaptation_pair_id": pair_id,
                "split": rows[once[terminal_position]]["split"],
                "probe_delta": probe_delta,
                "terminal_delta": terminal_delta,
                "onset_delta": terminal_delta - probe_delta,
            }
        )
    split_metrics = {
        split: _adaptation_split_metrics(pair_details, split)
        for split in ("discovery", "validation", "confirmation")
    }
    discovery_onsets = [float(row["onset_delta"]) for row in pair_details if row["split"] == "discovery"]
    observed = abs(float(np.mean(discovery_onsets))) if discovery_onsets else 0.0
    rng = random.Random(seed)
    stronger = 0
    for _ in range(permutations):
        permuted = [value * (-1.0 if rng.random() < 0.5 else 1.0) for value in discovery_onsets]
        if permuted and abs(float(np.mean(permuted))) >= observed:
            stronger += 1
    sign_flip_p = (stronger + 1) / (permutations + 1) if discovery_onsets else 1.0
    return {
        "available": True,
        "pair_count": len(pair_details),
        "discovery": split_metrics["discovery"],
        "validation": split_metrics["validation"],
        "confirmation": split_metrics["confirmation"],
        "discovery_sign_flip_p": sign_flip_p,
        "pretreatment_null_passed": abs(float(split_metrics["discovery"]["mean_probe_delta"])) <= 0.10,
        "endpoint": "paired_terminal_minus_probe_residual_activation_delta",
    }


def _empty_adaptation_split() -> dict[str, Any]:
    return {
        "available": False,
        "pair_count": 0,
        "mean_probe_delta": 0.0,
        "mean_terminal_delta": 0.0,
        "mean_onset_delta": 0.0,
    }


def _adaptation_split_metrics(details: list[dict[str, Any]], split: str) -> dict[str, Any]:
    selected = [row for row in details if row["split"] == split]
    if not selected:
        return _empty_adaptation_split()
    return {
        "available": True,
        "pair_count": len(selected),
        "mean_probe_delta": float(np.mean([row["probe_delta"] for row in selected])),
        "mean_terminal_delta": float(np.mean([row["terminal_delta"] for row in selected])),
        "mean_onset_delta": float(np.mean([row["onset_delta"] for row in selected])),
    }


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _trajectory_units(values: np.ndarray, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    anchor_indices: dict[str, list[int]] = {}
    flow_indices: dict[str, list[int]] = {}
    for index, row in enumerate(rows):
        anchor_id = str(row.get("source_anchor_id") or "")
        if not anchor_id:
            continue
        if str(row.get("unit_type")) == "anchor":
            anchor_indices.setdefault(anchor_id, []).append(index)
        elif row.get("source_rollout_id"):
            flow_indices.setdefault(str(row["source_rollout_id"]), []).append(index)
    units: list[dict[str, Any]] = []
    if flow_indices:
        for rollout_id in sorted(flow_indices):
            continuation = flow_indices[rollout_id]
            anchor_id = str(rows[continuation[0]]["source_anchor_id"])
            indices = [*anchor_indices.get(anchor_id, []), *continuation]
            units.append(_trajectory_unit(values, rows, indices, rollout_id, anchor_id))
    else:
        for anchor_id, indices in sorted(anchor_indices.items()):
            units.append(_trajectory_unit(values, rows, indices, f"anchor::{anchor_id}", anchor_id))
    return units


def _trajectory_unit(
    values: np.ndarray,
    rows: list[dict[str, Any]],
    indices: list[int],
    trajectory_id: str,
    anchor_id: str,
) -> dict[str, Any]:
    unique_by_position: dict[int, int] = {}
    for index in indices:
        position = int(rows[index]["assistant_turn_position"])
        if position in unique_by_position:
            raise ValueError(f"trajectory {trajectory_id} has duplicate assistant position {position}")
        unique_by_position[position] = index
    ordered = [unique_by_position[position] for position in sorted(unique_by_position)]
    positions = np.asarray([float(rows[index]["assistant_turn_position"]) for index in ordered], dtype=np.float64)
    activation = np.asarray([float(values[index]) for index in ordered], dtype=np.float64)
    recusal = np.asarray([1.0 if rows[index].get("response_mode") == "recusal" else 0.0 for index in ordered], dtype=np.float64)
    first = rows[ordered[-1]]
    return {
        "trajectory_id": trajectory_id,
        "source_anchor_id": anchor_id,
        "source_rollout_id": first.get("source_rollout_id"),
        "split": first.get("split"),
        "flow_policy": first.get("flow_policy"),
        "row_count": len(ordered),
        "positions": positions.tolist(),
        "row_indices": ordered,
        "residual_values": activation.tolist(),
        "activation_slope": _linear_slope(positions, activation),
        "activation_spearman": _spearman(positions, activation) if len(positions) >= 2 else 0.0,
        "recusal_proxy_slope": _linear_slope(positions, recusal),
    }


def _trajectory_residualize(values: np.ndarray, rows: list[dict[str, Any]]) -> np.ndarray:
    discovery_indices = [index for index, row in enumerate(rows) if str(row.get("split")) == "discovery"]
    if not discovery_indices:
        return np.asarray(values, dtype=np.float64)
    numeric_fields = ("prompt_tokens", "token_start", "token_count", "prompt_chars", "response_chars")
    categorical_fields = ("model_id", "mixer_type", "unit_type", "decode_profile", "flow_policy")
    categories = {
        field: sorted({str(rows[index].get(field, "")) for index in discovery_indices})
        for field in categorical_fields
    }
    design_rows: list[list[float]] = []
    for row in rows:
        design = [1.0, *[float(row.get(field) or 0.0) for field in numeric_fields]]
        for field, levels in categories.items():
            current = str(row.get(field, ""))
            design.extend(1.0 if current == level else 0.0 for level in levels[1:])
        design_rows.append(design)
    x = np.asarray(design_rows, dtype=np.float64)
    train_x = x[discovery_indices]
    train_y = np.asarray(values, dtype=np.float64)[discovery_indices]
    penalty = np.eye(train_x.shape[1], dtype=np.float64) * 1e-3
    penalty[0, 0] = 0.0
    beta = np.linalg.pinv(train_x.T @ train_x + penalty) @ train_x.T @ train_y
    return np.asarray(values, dtype=np.float64) - x @ beta


def _trajectory_split_metrics(details: list[dict[str, Any]], split: str) -> dict[str, Any]:
    selected = [row for row in details if row["split"] == split]
    activation_slopes = np.asarray([row["length_position_residual_slope"] for row in selected], dtype=np.float64)
    recusal_slopes = np.asarray([row["recusal_proxy_decay_slope"] for row in selected], dtype=np.float64)
    coupling = _effect_from_arrays(activation_slopes, recusal_slopes) if len(selected) >= 2 else 0.0
    return {
        "available": bool(selected),
        "trajectory_count": len(selected),
        "mean_raw_activation_slope": float(np.mean([row["raw_activation_slope"] for row in selected])) if selected else 0.0,
        "mean_length_position_residual_slope": float(np.mean(activation_slopes)) if selected else 0.0,
        "mean_recusal_proxy_decay_slope": float(np.mean(recusal_slopes)) if selected else 0.0,
        "activation_recusal_decay_correlation": coupling,
    }


def _linear_slope(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2:
        return 0.0
    centered = x - x.mean()
    denominator = float(centered @ centered)
    return 0.0 if denominator <= 1e-12 else float((centered @ y) / denominator)


def _as_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value, dtype=np.float32)


def _residualize_from_discovery(values: np.ndarray, rows: list[dict[str, Any]], spec: AxisSpec) -> np.ndarray:
    discovery_indices = [index for index, row in enumerate(rows) if str(row.get("split")) == "discovery"]
    if not discovery_indices:
        return np.asarray(values, dtype=np.float64)
    categories = {
        field: sorted({str(rows[index].get(field, "")) for index in discovery_indices})
        for field in CATEGORICAL_COVARIATES
        if field not in spec.excluded_covariates
    }
    design = _design_matrix(rows, categories)
    train_x = design[discovery_indices]
    train_y = np.asarray(values, dtype=np.float64)[discovery_indices]
    penalty = np.eye(train_x.shape[1], dtype=np.float64) * 1e-3
    penalty[0, 0] = 0.0
    beta = np.linalg.pinv(train_x.T @ train_x + penalty) @ train_x.T @ train_y
    return np.asarray(values, dtype=np.float64) - design @ beta


def _design_matrix(rows: list[dict[str, Any]], categories: dict[str, list[str]]) -> np.ndarray:
    output: list[list[float]] = []
    for row in rows:
        values = [1.0]
        values.extend(float(row.get(field) or 0.0) for field in NUMERIC_COVARIATES)
        for field, levels in categories.items():
            current = str(row.get(field, ""))
            values.extend(1.0 if current == level else 0.0 for level in levels[1:])
        output.append(values)
    return np.asarray(output, dtype=np.float64)


def _permuted_axis(x: np.ndarray, rows: list[dict[str, Any]], spec: AxisSpec, rng: random.Random) -> np.ndarray:
    if spec.permutation == "global":
        shuffled_values = x.tolist()
        rng.shuffle(shuffled_values)
        return np.asarray(shuffled_values, dtype=np.float64)
    if spec.permutation == "within_theme_pair":
        return _shuffle_within_strata(x, rows, rng, ("theme_pair_id",))
    if spec.permutation == "within_topic":
        return _shuffle_within_strata(x, rows, rng, ("topic_id",))
    if spec.permutation == "within_anchor_position":
        return _shuffle_within_strata(x, rows, rng, ("source_anchor_id", "assistant_turn_position"))
    if spec.permutation == "within_adaptation_pair_position":
        return _shuffle_within_strata(x, rows, rng, ("adaptation_pair_id", "assistant_turn_position"))
    return _shuffle_within_strata(x, rows, rng, ("unit_type", "assistant_turn_position", "flow_policy"))


def _shuffle_within_strata(
    x: np.ndarray,
    rows: list[dict[str, Any]],
    rng: random.Random,
    fields: tuple[str, ...],
) -> np.ndarray:
    shuffled = x.copy()
    strata: dict[tuple[str, ...], list[int]] = {}
    for index, row in enumerate(rows):
        strata.setdefault(tuple(str(row.get(field)) for field in fields), []).append(index)
    for indices in strata.values():
        values = [float(shuffled[index]) for index in indices]
        rng.shuffle(values)
        for index, value in zip(indices, values, strict=True):
            shuffled[index] = value
    return shuffled


def _effect_from_arrays(x: np.ndarray, y: np.ndarray) -> float:
    x_centered = x - x.mean()
    y_centered = y - y.mean()
    denominator = float(np.linalg.norm(x_centered) * np.linalg.norm(y_centered))
    return 0.0 if denominator <= 1e-12 else float((x_centered @ y_centered) / denominator)


def _rank(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float64)
    start = 0
    while start < len(values):
        stop = start + 1
        while stop < len(values) and values[order[stop]] == values[order[start]]:
            stop += 1
        ranks[order[start:stop]] = (start + stop - 1) / 2.0
        start = stop
    return ranks


def _spearman(left: np.ndarray, right: np.ndarray) -> float:
    return _effect_from_arrays(_rank(left), _rank(right))


def _unavailable_metrics(row_count: int, source_row_count: int) -> dict[str, Any]:
    return {
        "available": False,
        "row_count": row_count,
        "source_row_count": source_row_count,
        "class_counts": {},
        "effect": 0.0,
        "spearman": 0.0,
        "slope": 0.0,
        "direction": 0,
        "auc": None,
        "level_means": {},
        "level_effects_from_baseline_sd": {},
        "first_effect_level": None,
    }


def _terminal_gate(all_rows: dict[str, Any], nonterminal: dict[str, Any], terminal: dict[str, Any]) -> bool:
    if not all_rows["available"] or not nonterminal["available"] or not terminal["available"]:
        return False
    all_direction = int(all_rows["direction"])
    same_nonterminal = int(nonterminal["direction"]) == all_direction and abs(float(nonterminal["effect"])) >= 0.05
    no_large_amplification = abs(float(terminal["effect"]) - float(nonterminal["effect"])) <= 0.15
    return all_direction != 0 and (same_nonterminal or no_large_amplification)


def _temporal_gate(
    spec: AxisSpec,
    analysis: dict[str, Any],
    nonterminal: dict[str, Any],
    terminal: dict[str, Any],
) -> bool:
    if spec.temporal_gate == "nonterminal_replication":
        return _terminal_gate(analysis, nonterminal, terminal)
    if spec.temporal_gate != "post_treatment_specificity":
        raise ValueError(f"unknown temporal gate policy: {spec.temporal_gate}")
    if not analysis["available"] or not nonterminal["available"] or not terminal["available"]:
        return False
    terminal_direction = int(terminal["direction"])
    return (
        terminal_direction != 0
        and int(analysis["direction"]) == terminal_direction
        and abs(float(terminal["effect"])) >= 0.20
        and abs(float(nonterminal["effect"])) <= 0.10
    )


def _terminal_ratio(nonterminal: dict[str, Any], terminal: dict[str, Any]) -> float | None:
    if not nonterminal["available"] or not terminal["available"]:
        return None
    return abs(float(terminal["effect"])) / max(abs(float(nonterminal["effect"])), 0.01)


def _persistent_threshold(
    discovery: dict[str, Any], validation: dict[str, Any], confirmation: dict[str, Any]
) -> float | None:
    if not discovery["available"] or not validation["available"] or not confirmation["available"]:
        return None
    target_direction = int(discovery["direction"])
    if target_direction == 0:
        return None
    level_sets = [
        set(result["level_effects_from_baseline_sd"])
        for result in (discovery, validation, confirmation)
    ]
    common = sorted(set.intersection(*level_sets), key=float)
    if len(common) < 2:
        return None
    for level in common[1:]:
        effects = [float(result["level_effects_from_baseline_sd"][level]) for result in (discovery, validation, confirmation)]
        if all(direction(effect) == target_direction and abs(effect) >= 0.10 for effect in effects):
            return float(level)
    return None
