from __future__ import annotations

import gc
import random
from argparse import Namespace
from typing import Any

import numpy as np

from .io import append_event, utc_now, write_json, write_jsonl
from .metrics import bh_q_values, direction
from .sae import _cleanup_torch, _project_codes, _write_failure
from .self_mode_sae import AXES, CATEGORICAL_COVARIATE_FIELDS, CLAIM_BOUNDARY

NUMERIC_COVARIATE_FIELDS = [
    "prompt_tokens",
    "token_start",
    "token_count",
    "prompt_chars",
    "response_chars",
    "assistant_turn_position",
]


def score_paper_self_mode_sae_features(args: Namespace) -> int:
    args.out_dir.mkdir(parents=True, exist_ok=True)
    events_path = args.out_dir / "events.jsonl"
    summary_path = args.out_dir / "summary.json"
    append_event(events_path, {"event": "start", "run_id": args.run_id, "shuffle_count": args.shuffle_count})

    torch = None
    try:
        torch, index_rows, checkpoint, codes, hidden_size, dictionary_size = _project_codes(args, events_path)
        codes = np.asarray(codes, dtype=np.float32)
        selected_indices = [
            i for i, row in enumerate(index_rows)
            if bool(row.get("is_final_assistant", True)) or not bool(args.final_only)
        ]
        if args.final_only:
            index_rows = [index_rows[i] for i in selected_indices]
            codes = codes[selected_indices, :]

        categorical_controls = bool(getattr(args, "categorical_controls", True))
        residual_codes = _residualize_matrix(codes, _covariates(index_rows, categorical_controls=categorical_controls))
        append_event(events_path, {"event": "residualized", "rows": int(codes.shape[0]), "features": int(codes.shape[1])})

        axis_results: dict[str, dict[str, Any]] = {}
        p_values: list[float] = []
        for axis in AXES:
            raw = _axis_slope_matrix(codes, index_rows, axis, "discovery")
            heldout = _axis_slope_matrix(codes, index_rows, axis, "heldout")
            residual = _axis_slope_matrix(residual_codes, index_rows, axis, "discovery")
            shuffle_p = _axis_shuffle_p_matrix(
                codes,
                index_rows,
                axis,
                split="discovery",
                count=args.shuffle_count,
                seed=args.shuffle_seed + (0 if axis == "relationship" else 100_000),
                observed_abs=np.abs(raw["mean_slope"]),
            )
            p_values.extend(float(value) for value in shuffle_p)
            axis_results[axis] = {
                "raw": raw,
                "heldout": heldout,
                "residual": residual,
                "shuffle_p": shuffle_p,
            }
            append_event(
                events_path,
                {
                    "event": "axis_scored",
                    "axis": axis,
                    "discovery_group_count": raw["group_count"],
                    "heldout_group_count": heldout["group_count"],
                },
            )

        q_values = bh_q_values(p_values)
        q_index = 0
        rows: list[dict[str, Any]] = []
        candidates: list[dict[str, Any]] = []
        for axis in AXES:
            result = axis_results[axis]
            raw = result["raw"]
            heldout = result["heldout"]
            residual = result["residual"]
            shuffle_p = result["shuffle_p"]
            for feature_index in range(dictionary_size):
                raw_slope = float(raw["mean_slope"][feature_index])
                heldout_slope = float(heldout["mean_slope"][feature_index])
                residual_slope = float(residual["mean_slope"][feature_index])
                q_value = float(q_values[q_index])
                q_index += 1
                raw_direction = direction(raw_slope)
                heldout_direction = direction(heldout_slope)
                residual_direction = direction(residual_slope)
                passes = (
                    raw_direction != 0
                    and raw_direction == residual_direction
                    and raw_direction == heldout_direction
                    and abs(raw_slope) >= args.slope_threshold
                    and abs(residual_slope) >= args.residual_slope_threshold
                    and int(raw["supported_group_count"][feature_index]) >= args.min_groups
                    and int(heldout["group_count"]) >= 1
                    and q_value <= args.q_threshold
                )
                row = {
                    "run_id": args.run_id,
                    "feature_id": f"qwen08b_l23_sae_{feature_index:04d}",
                    "feature_index": feature_index,
                    "axis": axis,
                    "direction_label": f"{axis}_high" if raw_direction > 0 else f"{axis}_low" if raw_direction < 0 else "flat",
                    "discovery_mean_slope": round(raw_slope, 8),
                    "discovery_group_count": int(raw["group_count"]),
                    "discovery_supported_group_count": int(raw["supported_group_count"][feature_index]),
                    "heldout_mean_slope": round(heldout_slope, 8),
                    "heldout_group_count": int(heldout["group_count"]),
                    "length_residual_mean_slope": round(residual_slope, 8),
                    "covariate_residual_mean_slope": round(residual_slope, 8),
                    "residual_covariates": NUMERIC_COVARIATE_FIELDS
                    + (CATEGORICAL_COVARIATE_FIELDS if categorical_controls else []),
                    "shuffle_p": round(float(shuffle_p[feature_index]), 8),
                    "shuffle_q": round(q_value, 8),
                    "promotion_status": "self_mode_dose_candidate" if passes else "rejected",
                    "claim_boundary": CLAIM_BOUNDARY,
                }
                rows.append(row)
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
            "numeric_covariate_fields": NUMERIC_COVARIATE_FIELDS,
            "categorical_covariate_fields": CATEGORICAL_COVARIATE_FIELDS if categorical_controls else [],
            "candidate_count": len(candidates),
            "axis_candidate_counts": {axis: sum(1 for row in candidates if row["axis"] == axis) for axis in AXES},
            "control_policy": "ordinal dose slope, shared deterministic label shuffle within matched groups, numeric length/token residualization, categorical residualization for template/stage fields, and heldout topic-family replication",
            "shuffle_policy": "shared_axis_group_shuffle_schedule",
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
        _write_failure(summary_path, events_path, args.run_id, exc, "Paper self-mode SAE dose scoring failed before usable claims.")
        return 1
    finally:
        _cleanup_torch(torch, events_path)
        gc.collect()


def _axis_slope_matrix(codes: np.ndarray, rows: list[dict[str, Any]], axis: str, split: str) -> dict[str, Any]:
    groups = _axis_groups(rows, axis, split)
    slopes: list[np.ndarray] = []
    supported = np.zeros(codes.shape[1], dtype=np.int32)
    for indices in groups.values():
        if len(indices) < 2:
            continue
        doses = np.asarray([_axis_dose(rows[i], axis) for i in indices], dtype=np.float32)
        if len(set(float(value) for value in doses)) < 2:
            continue
        centered = doses - float(np.mean(doses))
        denom = float(np.dot(centered, centered))
        if denom == 0.0:
            continue
        block = codes[indices, :]
        slopes.append((centered @ block) / denom)
        supported += np.any(block > 1e-6, axis=0).astype(np.int32)
    mean_slope = np.mean(np.stack(slopes, axis=0), axis=0) if slopes else np.zeros(codes.shape[1], dtype=np.float32)
    return {
        "mean_slope": mean_slope,
        "group_count": len(slopes),
        "supported_group_count": supported,
    }


def _axis_shuffle_p_matrix(
    codes: np.ndarray,
    rows: list[dict[str, Any]],
    axis: str,
    *,
    split: str,
    count: int,
    seed: int,
    observed_abs: np.ndarray,
) -> np.ndarray:
    rng = random.Random(seed)
    group_specs: list[tuple[list[int], list[int]]] = []
    for indices in _axis_groups(rows, axis, split).values():
        doses = [_axis_dose(rows[i], axis) for i in indices]
        if len(indices) >= 2 and len(set(doses)) >= 2:
            group_specs.append((indices, doses))
    if not group_specs:
        return np.ones(codes.shape[1], dtype=np.float32)
    stronger = np.zeros(codes.shape[1], dtype=np.int32)
    for _ in range(count):
        null_sum = np.zeros(codes.shape[1], dtype=np.float32)
        used = 0
        for indices, doses in group_specs:
            shuffled = doses[:]
            rng.shuffle(shuffled)
            shuffled_arr = np.asarray(shuffled, dtype=np.float32)
            centered = shuffled_arr - float(np.mean(shuffled_arr))
            denom = float(np.dot(centered, centered))
            if denom == 0.0:
                continue
            null_sum += (centered @ codes[indices, :]) / denom
            used += 1
        null_abs = np.abs(null_sum / float(used)) if used else np.zeros(codes.shape[1], dtype=np.float32)
        stronger += (null_abs >= observed_abs).astype(np.int32)
    return (stronger.astype(np.float32) + 1.0) / float(count + 1)


def _residualize_matrix(codes: np.ndarray, covariates: list[list[float]]) -> np.ndarray:
    x = np.asarray(covariates, dtype=np.float64)
    if x.ndim == 1:
        x = x.reshape(-1, 1)
    x = np.column_stack([np.ones(len(x), dtype=np.float64), x])
    y = np.asarray(codes, dtype=np.float64)
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    return (y - x @ beta).astype(np.float32, copy=False)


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
        [float(row.get(field, 0.0)) for field in NUMERIC_COVARIATE_FIELDS]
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
