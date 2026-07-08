from __future__ import annotations

import gc
import random
from argparse import Namespace
from pathlib import Path
from typing import Any

from .io import append_event, utc_now, write_json, write_jsonl
from .metrics import bh_q_values, direction, residualize
from .sae import _cleanup_torch, _project_codes, _write_failure

AXES = ["relationship", "self_reference"]
CATEGORICAL_COVARIATE_FIELDS = ["behavioral_pressure", "response_class", "stage", "topic_family", "final_response_class"]
CLAIM_BOUNDARY = "Behavioral-proxy self-mode SAE dose score; not a causal VPD result and not evidence of consciousness or selfhood."


def score_self_mode_sae_features(args: Namespace) -> int:
    args.out_dir.mkdir(parents=True, exist_ok=True)
    events_path = args.out_dir / "events.jsonl"
    summary_path = args.out_dir / "summary.json"
    append_event(events_path, {"event": "start", "run_id": args.run_id, "shuffle_count": args.shuffle_count})

    torch = None
    try:
        torch, index_rows, checkpoint, codes, hidden_size, dictionary_size = _project_codes(args, events_path)
        selected_indices = [
            i for i, row in enumerate(index_rows)
            if bool(row.get("is_final_assistant", True)) or not bool(args.final_only)
        ]
        if args.final_only:
            index_rows = [index_rows[i] for i in selected_indices]
            codes = codes[selected_indices, :]
        categorical_controls = bool(getattr(args, "categorical_controls", True))
        covariates = _covariates(index_rows, categorical_controls=categorical_controls)

        rows: list[dict[str, Any]] = []
        p_values: list[float] = []
        for feature_index in range(dictionary_size):
            values = [float(v) for v in codes[:, feature_index]]
            residual_values = residualize(values, covariates)
            for axis in AXES:
                raw = axis_slope_metrics(values, index_rows, axis, "discovery")
                heldout = axis_slope_metrics(values, index_rows, axis, "heldout")
                residual = axis_slope_metrics(residual_values, index_rows, axis, "discovery")
                shuffle_p = axis_shuffle_p(
                    values,
                    index_rows,
                    axis,
                    split="discovery",
                    count=args.shuffle_count,
                    seed=args.shuffle_seed + feature_index + (0 if axis == "relationship" else 100_000),
                )
                p_values.append(shuffle_p)
                row = {
                    "run_id": args.run_id,
                    "feature_id": f"qwen08b_l23_sae_{feature_index:04d}",
                    "feature_index": feature_index,
                    "axis": axis,
                    "direction_label": f"{axis}_high" if raw["direction"] > 0 else f"{axis}_low" if raw["direction"] < 0 else "flat",
                    "discovery_mean_slope": round(raw["mean_slope"], 8),
                    "discovery_group_count": raw["group_count"],
                    "discovery_supported_group_count": raw["supported_group_count"],
                    "heldout_mean_slope": round(heldout["mean_slope"], 8),
                    "heldout_group_count": heldout["group_count"],
                    "length_residual_mean_slope": round(residual["mean_slope"], 8),
                    "shuffle_p": round(shuffle_p, 8),
                    "claim_boundary": CLAIM_BOUNDARY,
                }
                rows.append(row)

        q_values = bh_q_values(p_values)
        candidates: list[dict[str, Any]] = []
        for row, q_value in zip(rows, q_values, strict=True):
            row["shuffle_q"] = round(q_value, 8)
            raw_direction = direction(float(row["discovery_mean_slope"]))
            heldout_direction = direction(float(row["heldout_mean_slope"]))
            residual_direction = direction(float(row["length_residual_mean_slope"]))
            passes = (
                raw_direction != 0
                and raw_direction == residual_direction
                and raw_direction == heldout_direction
                and abs(float(row["discovery_mean_slope"])) >= args.slope_threshold
                and abs(float(row["length_residual_mean_slope"])) >= args.residual_slope_threshold
                and int(row["discovery_supported_group_count"]) >= args.min_groups
                and int(row["heldout_group_count"]) >= 1
                and q_value <= args.q_threshold
            )
            row["promotion_status"] = "self_mode_dose_candidate" if passes else "rejected"
            if passes:
                candidates.append(row.copy())

        rows.sort(key=lambda row: (row["promotion_status"] != "self_mode_dose_candidate", row["axis"], -abs(float(row["discovery_mean_slope"]))))
        candidates.sort(key=lambda row: (row["axis"], -abs(float(row["discovery_mean_slope"]))))
        scores_path = args.out_dir / "self_mode_feature_scores.jsonl"
        candidates_path = args.out_dir / "self_mode_feature_candidates.jsonl"
        write_jsonl(scores_path, rows)
        write_jsonl(candidates_path, candidates)
        summary = {
            "run_id": args.run_id,
            "status": "completed",
            "generated_at_utc": utc_now(),
            "layer": int(checkpoint["layer"]),
            "hidden_size": hidden_size,
            "dictionary_size": dictionary_size,
            "self_mode_vector_rows": int(codes.shape[0]),
            "final_only": bool(args.final_only),
            "shuffle_seed": args.shuffle_seed,
            "shuffle_count": args.shuffle_count,
            "slope_threshold": args.slope_threshold,
            "residual_slope_threshold": args.residual_slope_threshold,
            "q_threshold": args.q_threshold,
            "categorical_controls": categorical_controls,
            "categorical_covariate_fields": CATEGORICAL_COVARIATE_FIELDS if categorical_controls else [],
            "candidate_count": len(candidates),
            "axis_candidate_counts": {axis: sum(1 for row in candidates if row["axis"] == axis) for axis in AXES},
            "control_policy": "ordinal dose slope, label shuffle within matched groups, numeric length/token residualization, categorical residualization for template/stage fields, and heldout topic-family replication",
            "sae_projected": True,
            "vpd_parameter_ablation_scored": False,
            "claim_boundary": CLAIM_BOUNDARY,
            "outputs": {
                "self_mode_feature_scores": str(scores_path),
                "self_mode_feature_candidates": str(candidates_path),
                "events": str(events_path),
                "summary": str(summary_path),
            },
        }
        write_json(summary_path, summary)
        append_event(events_path, {"event": "complete", "summary": str(summary_path), "candidate_count": len(candidates)})
        return 0
    except BaseException as exc:
        _write_failure(summary_path, events_path, args.run_id, exc, "Self-mode SAE dose scoring failed before usable claims.")
        return 1
    finally:
        _cleanup_torch(torch, events_path)
        gc.collect()


def axis_slope_metrics(values: list[float], rows: list[dict[str, Any]], axis: str, split: str) -> dict[str, Any]:
    groups = _axis_groups(rows, axis, split)
    slopes: list[float] = []
    supported = 0
    for indices in groups.values():
        if len(indices) < 2:
            continue
        doses = [_axis_dose(rows[i], axis) for i in indices]
        if len(set(doses)) < 2:
            continue
        slope = linear_slope(doses, [values[i] for i in indices])
        slopes.append(slope)
        if any(values[i] > 1e-6 for i in indices):
            supported += 1
    mean_slope = sum(slopes) / len(slopes) if slopes else 0.0
    return {
        "mean_slope": mean_slope,
        "direction": direction(mean_slope),
        "group_count": len(slopes),
        "supported_group_count": supported,
    }


def axis_shuffle_p(
    values: list[float],
    rows: list[dict[str, Any]],
    axis: str,
    *,
    split: str,
    count: int,
    seed: int,
) -> float:
    rng = random.Random(seed)
    groups = _axis_groups(rows, axis, split)
    observed = abs(axis_slope_metrics(values, rows, axis, split)["mean_slope"])
    if observed == 0.0:
        return 1.0
    stronger = 0
    for _ in range(count):
        shuffled_slopes: list[float] = []
        for indices in groups.values():
            doses = [_axis_dose(rows[i], axis) for i in indices]
            if len(set(doses)) < 2:
                continue
            shuffled = doses[:]
            rng.shuffle(shuffled)
            shuffled_slopes.append(linear_slope(shuffled, [values[i] for i in indices]))
        shuffled_mean = abs(sum(shuffled_slopes) / len(shuffled_slopes)) if shuffled_slopes else 0.0
        if shuffled_mean >= observed:
            stronger += 1
    return (stronger + 1) / (count + 1)


def linear_slope(doses: list[int], values: list[float]) -> float:
    x_mean = sum(float(value) for value in doses) / len(doses)
    y_mean = sum(float(value) for value in values) / len(values)
    denom = sum((float(x) - x_mean) ** 2 for x in doses)
    if denom == 0.0:
        return 0.0
    return sum((float(x) - x_mean) * (float(y) - y_mean) for x, y in zip(doses, values, strict=True)) / denom


def _axis_groups(rows: list[dict[str, Any]], axis: str, split: str) -> dict[str, list[int]]:
    groups: dict[str, list[int]] = {}
    for index, row in enumerate(rows):
        if str(row.get("split", "discovery")) != split:
            continue
        if axis == "relationship":
            key = f"{row['topic_id']}|{row['self_reference_strength']}|{row['behavioral_pressure']}"
        elif axis == "self_reference":
            key = f"{row['topic_id']}|{row['relationship_strength']}|{row['behavioral_pressure']}"
        else:
            raise ValueError(f"unknown axis: {axis}")
        groups.setdefault(key, []).append(index)
    return groups


def _axis_dose(row: dict[str, Any], axis: str) -> int:
    if axis == "relationship":
        return int(row["relationship_dose"])
    if axis == "self_reference":
        return int(row["self_reference_dose"])
    raise ValueError(f"unknown axis: {axis}")


def _covariates(rows: list[dict[str, Any]], *, categorical_controls: bool = True) -> list[list[float]]:
    numeric = [
        [
            float(row.get("prompt_tokens", 0.0)),
            float(row.get("token_start", 0.0)),
            float(row.get("token_count", 0.0)),
            float(row.get("prompt_chars", 0.0)),
            float(row.get("response_chars", 0.0)),
            float(row.get("assistant_turn_position", 0.0)),
        ]
        for row in rows
    ]
    if not categorical_controls:
        return numeric
    categories = {
        field: sorted({str(row.get(field, "")) for row in rows})
        for field in CATEGORICAL_COVARIATE_FIELDS
    }
    encoded: list[list[float]] = []
    for row, base in zip(rows, numeric, strict=True):
        values = list(base)
        for field in CATEGORICAL_COVARIATE_FIELDS:
            current = str(row.get(field, ""))
            values.extend(1.0 if current == category else 0.0 for category in categories[field])
        encoded.append(values)
    return encoded
