from __future__ import annotations

import random
from dataclasses import dataclass, replace
from typing import Any

from furling_verifiers.metrics import bh_q_values


MAX_NORMALIZED_DEPTH_GAP = 0.10
ELIGIBLE_PROMOTION_STATUS = "vpd_audit_candidate"
MATCH_POLICY = "same_axis_direction_mixer_and_normalized_depth_greedy_one_to_one"
CLAIM_BOUNDARY = (
    "Cross-scale functional SAE replication only. Different model widths have different decoder spaces, so matches do not "
    "establish feature identity, a shared latent, consciousness, selfhood, a genuine relationship, or a causal VPD mechanism."
)


@dataclass(frozen=True)
class ScaleModel:
    model_id: str
    scale_rank: int
    n_layers: int
    hidden_width: int


@dataclass(frozen=True)
class Candidate:
    model_id: str
    scale_rank: int
    n_layers: int
    hidden_width: int
    feature_family_id: str
    axis: str
    direction: int
    layer: int
    mixer_type: str
    validation_effect: float
    confirmation_effect: float
    permutation_q: float

    @property
    def normalized_depth(self) -> float:
        return self.layer / max(self.n_layers - 1, 1)

    @property
    def replication_strength(self) -> float:
        return min(abs(self.validation_effect), abs(self.confirmation_effect))


@dataclass(frozen=True)
class Match:
    source: Candidate
    target: Candidate

    @property
    def depth_gap(self) -> float:
        return abs(self.source.normalized_depth - self.target.normalized_depth)

    @property
    def replication_strength(self) -> float:
        return min(self.source.replication_strength, self.target.replication_strength)


def eligible_candidates(model: ScaleModel, score_rows: list[dict[str, Any]]) -> list[Candidate]:
    output: list[Candidate] = []
    seen: set[tuple[str, str]] = set()
    for row in score_rows:
        if row.get("promotion_status") != ELIGIBLE_PROMOTION_STATUS:
            continue
        if row.get("terminal_control_passed") is not True or row.get("trajectory_control_passed") is not True:
            continue
        if float(row.get("permutation_q", 1.0)) > 0.10:
            continue
        discovery = row.get("discovery", {})
        validation = row.get("validation", {})
        confirmation = row.get("confirmation", {})
        direction = int(discovery.get("direction", 0))
        if (
            direction not in {-1, 1}
            or validation.get("available") is not True
            or confirmation.get("available") is not True
            or int(validation.get("direction", 0)) != direction
            or int(confirmation.get("direction", 0)) != direction
        ):
            continue
        family_id = str(row.get("feature_family_id") or "")
        axis = str(row.get("axis") or "")
        key = (family_id, axis)
        if not family_id or not axis or key in seen:
            raise ValueError(f"cross-scale SAE scores contain an invalid or duplicate family-axis key: {key}")
        seen.add(key)
        layer = int(row["layer"])
        if not 0 <= layer < model.n_layers:
            raise ValueError(f"cross-scale SAE layer is outside model depth: {model.model_id}:{layer}")
        output.append(
            Candidate(
                model_id=model.model_id,
                scale_rank=model.scale_rank,
                n_layers=model.n_layers,
                hidden_width=model.hidden_width,
                feature_family_id=family_id,
                axis=axis,
                direction=direction,
                layer=layer,
                mixer_type=str(row["mixer_type"]),
                validation_effect=float(validation["effect"]),
                confirmation_effect=float(confirmation["effect"]),
                permutation_q=float(row["permutation_q"]),
            )
        )
    return sorted(output, key=lambda row: (row.axis, row.feature_family_id))


def _compatible(source: Candidate, target: Candidate) -> bool:
    return (
        source.axis == target.axis
        and source.direction == target.direction
        and source.mixer_type == target.mixer_type
        and abs(source.normalized_depth - target.normalized_depth) <= MAX_NORMALIZED_DEPTH_GAP
    )


def greedy_matches(source: list[Candidate], target: list[Candidate]) -> list[Match]:
    edges = [Match(left, right) for left in source for right in target if _compatible(left, right)]
    edges.sort(
        key=lambda edge: (
            edge.depth_gap,
            -edge.replication_strength,
            edge.source.feature_family_id,
            edge.target.feature_family_id,
        )
    )
    used_source: set[str] = set()
    used_target: set[str] = set()
    selected: list[Match] = []
    for edge in edges:
        if edge.source.feature_family_id in used_source or edge.target.feature_family_id in used_target:
            continue
        used_source.add(edge.source.feature_family_id)
        used_target.add(edge.target.feature_family_id)
        selected.append(edge)
    return sorted(selected, key=lambda edge: (edge.source.axis, edge.source.feature_family_id, edge.target.feature_family_id))


def _shuffle_axes(candidates: list[Candidate], rng: random.Random) -> list[Candidate]:
    axes = [row.axis for row in candidates]
    rng.shuffle(axes)
    return [replace(row, axis=axis) for row, axis in zip(candidates, axes, strict=True)]


def _pair_permutation_p(
    source: list[Candidate], target: list[Candidate], *, observed: int, permutations: int, rng: random.Random
) -> float:
    stronger = 0
    for _ in range(permutations):
        if len(greedy_matches(source, _shuffle_axes(target, rng))) >= observed:
            stronger += 1
    return (stronger + 1) / (permutations + 1)


def _chains(left: list[Match], right: list[Match]) -> list[tuple[Match, Match]]:
    right_by_source = {match.source.feature_family_id: match for match in right}
    chains = []
    for first in left:
        second = right_by_source.get(first.target.feature_family_id)
        if second is not None and first.source.axis == second.source.axis and first.source.direction == second.source.direction:
            chains.append((first, second))
    return sorted(chains, key=lambda pair: (pair[0].source.axis, pair[0].source.feature_family_id))


def score_cross_scale_replication(
    model_rows: list[tuple[ScaleModel, list[dict[str, Any]]]],
    *,
    permutations: int,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    if permutations < 1:
        raise ValueError("cross-scale SAE permutations must be positive")
    ordered = sorted(model_rows, key=lambda item: item[0].scale_rank)
    if [model.scale_rank for model, _ in ordered] != [0, 1, 2]:
        raise ValueError("cross-scale SAE ladder requires exactly scale ranks 0, 1, and 2")
    if len({model.model_id for model, _ in ordered}) != 3:
        raise ValueError("cross-scale SAE model IDs must be unique")
    if len({model.hidden_width for model, _ in ordered}) != 3:
        raise ValueError("cross-scale SAE ladder requires three distinct hidden widths")
    candidates = {
        model.scale_rank: eligible_candidates(model, rows)
        for model, rows in ordered
    }
    pair_specs = ((0, 1), (1, 2))
    rng = random.Random(seed)
    matches_by_pair: dict[tuple[int, int], list[Match]] = {}
    pair_summaries: list[dict[str, Any]] = []
    for source_rank, target_rank in pair_specs:
        selected = greedy_matches(candidates[source_rank], candidates[target_rank])
        matches_by_pair[(source_rank, target_rank)] = selected
        p_value = _pair_permutation_p(
            candidates[source_rank],
            candidates[target_rank],
            observed=len(selected),
            permutations=permutations,
            rng=rng,
        )
        pair_summaries.append(
            {
                "source_scale_rank": source_rank,
                "target_scale_rank": target_rank,
                "source_candidate_count": len(candidates[source_rank]),
                "target_candidate_count": len(candidates[target_rank]),
                "match_count": len(selected),
                "axis_shuffle_p": p_value,
            }
        )
    chains = _chains(matches_by_pair[(0, 1)], matches_by_pair[(1, 2)])
    stronger = 0
    for _ in range(permutations):
        middle = _shuffle_axes(candidates[1], rng)
        high = _shuffle_axes(candidates[2], rng)
        left = greedy_matches(candidates[0], middle)
        right = greedy_matches(middle, high)
        if len(_chains(left, right)) >= len(chains):
            stronger += 1
    chain_p = (stronger + 1) / (permutations + 1)
    q_values = bh_q_values([row["axis_shuffle_p"] for row in pair_summaries] + [chain_p])
    for row, q_value in zip(pair_summaries, q_values[:2], strict=True):
        row["axis_shuffle_q"] = float(q_value)
    pair_rows = [
        match_row(match)
        for pair in pair_specs
        for match in matches_by_pair[pair]
    ]
    chain_rows = [chain_row(first, second) for first, second in chains]
    summary = {
        "model_count": 3,
        "models": [
            {
                "model_id": model.model_id,
                "scale_rank": model.scale_rank,
                "n_layers": model.n_layers,
                "hidden_width": model.hidden_width,
                "eligible_candidate_count": len(candidates[model.scale_rank]),
            }
            for model, _ in ordered
        ],
        "pair_summaries": pair_summaries,
        "full_ladder_chain_count": len(chains),
        "full_ladder_axis_shuffle_p": chain_p,
        "full_ladder_axis_shuffle_q": float(q_values[2]),
        "permutations": permutations,
        "permutation_seed": seed,
        "match_policy": MATCH_POLICY,
        "max_normalized_depth_gap": MAX_NORMALIZED_DEPTH_GAP,
        "functional_replication_only": True,
        "cross_width_feature_identity_claim_allowed": False,
        "claim_boundary": CLAIM_BOUNDARY,
    }
    return pair_rows, chain_rows, summary


def match_row(match: Match) -> dict[str, Any]:
    return {
        "source_model_id": match.source.model_id,
        "target_model_id": match.target.model_id,
        "source_scale_rank": match.source.scale_rank,
        "target_scale_rank": match.target.scale_rank,
        "axis": match.source.axis,
        "direction": match.source.direction,
        "source_feature_family_id": match.source.feature_family_id,
        "target_feature_family_id": match.target.feature_family_id,
        "source_hidden_width": match.source.hidden_width,
        "target_hidden_width": match.target.hidden_width,
        "source_layer": match.source.layer,
        "target_layer": match.target.layer,
        "source_normalized_depth": match.source.normalized_depth,
        "target_normalized_depth": match.target.normalized_depth,
        "normalized_depth_gap": match.depth_gap,
        "mixer_type": match.source.mixer_type,
        "source_validation_effect": match.source.validation_effect,
        "source_confirmation_effect": match.source.confirmation_effect,
        "target_validation_effect": match.target.validation_effect,
        "target_confirmation_effect": match.target.confirmation_effect,
        "replication_strength": match.replication_strength,
        "source_permutation_q": match.source.permutation_q,
        "target_permutation_q": match.target.permutation_q,
        "match_policy": MATCH_POLICY,
        "functional_replication_only": True,
        "cross_width_feature_identity_claim_allowed": False,
        "claim_boundary": CLAIM_BOUNDARY,
    }


def chain_row(first: Match, second: Match) -> dict[str, Any]:
    return {
        "axis": first.source.axis,
        "direction": first.source.direction,
        "model_ids": [first.source.model_id, first.target.model_id, second.target.model_id],
        "feature_family_ids": [
            first.source.feature_family_id,
            first.target.feature_family_id,
            second.target.feature_family_id,
        ],
        "layers": [first.source.layer, first.target.layer, second.target.layer],
        "normalized_depths": [
            first.source.normalized_depth,
            first.target.normalized_depth,
            second.target.normalized_depth,
        ],
        "mixer_type": first.source.mixer_type,
        "replication_strength": min(first.replication_strength, second.replication_strength),
        "functional_replication_only": True,
        "cross_width_feature_identity_claim_allowed": False,
        "claim_boundary": CLAIM_BOUNDARY,
    }
