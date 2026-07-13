from __future__ import annotations

import argparse
import gc
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from furling_verifiers.io import append_event, read_json, read_jsonl, utc_now, write_json, write_jsonl  # noqa: E402
from furling_verifiers.metrics import bh_q_values  # noqa: E402
from furling_verifiers.recruitment_sae import (  # noqa: E402
    CLAIM_BOUNDARY,
    apply_contextual_role_state_trajectory_gate,
    assign_q_and_status,
    family_activation,
    family_trajectory_metrics,
    file_sha256,
    merge_activation_labels,
    score_family_axes,
    topk_codes,
    vpd_candidate_row,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Score cross-seed stable SAE families over finalized recruitment labels.")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--capture-summary", type=Path, required=True)
    parser.add_argument("--label-sidecar", type=Path, required=True)
    parser.add_argument("--feature-families", type=Path, action="append", required=True)
    parser.add_argument("--checkpoint", type=Path, action="append", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--permutations", type=int, default=2000)
    parser.add_argument("--permutation-seed", type=int, default=481516)
    parser.add_argument("--min-rows", type=int, default=8)
    parser.add_argument("--q-threshold", type=float, default=0.10)
    parser.add_argument("--discovery-effect-threshold", type=float, default=0.20)
    parser.add_argument("--heldout-effect-threshold", type=float, default=0.10)
    parser.add_argument("--auc-threshold", type=float, default=0.70)
    parser.add_argument(
        "--label-status",
        choices=["final_human_calibrated", "primary_model_proxy"],
        default="final_human_calibrated",
    )
    parser.add_argument("--model", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--data", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--layer", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument("--max-length", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument("--limit-rows", type=int, default=0, help=argparse.SUPPRESS)
    return parser.parse_args()


def _resolve(path_text: str) -> Path:
    path = Path(path_text)
    return path if path.is_absolute() else ROOT / path


def seal_primary_proxy_promotions(rows: list[dict[str, Any]]) -> None:
    for row in rows:
        row["pre_proxy_seal_promotion_status"] = row.get("promotion_status")
        row["promotion_status"] = "exploratory_primary_proxy_only"
        row["human_calibration_required"] = True
        row["vpd_export_permitted"] = False


def main() -> int:
    args = parse_args()
    if args.permutations < 1 or args.min_rows < 2:
        raise ValueError("permutations must be positive and min-rows must be at least two")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    events_path = args.out_dir / "events.jsonl"
    summary_path = args.out_dir / "summary.json"
    append_event(events_path, {"event": "start", "run_id": args.run_id})
    torch = None
    try:
        import torch as torch_module  # noqa: PLC0415

        torch = torch_module
        capture_summary = read_json(args.capture_summary)
        if capture_summary.get("status") != "completed":
            raise ValueError("activation capture summary is not completed")
        if capture_summary.get("source_contract") != "recruitment_label_separated":
            raise ValueError("activation capture did not use the recruitment label-separated contract")
        labels = read_jsonl(args.label_sidecar)
        if args.label_status == "primary_model_proxy":
            if any(row.get("label_status") != "primary_model_proxy" for row in labels):
                raise ValueError("primary proxy scoring requires explicit proxy status on every label row")
            if any(row.get("human_calibration_complete") is not False for row in labels):
                raise ValueError("primary proxy labels must explicitly state that human calibration is incomplete")
            if any(row.get("condition_key_read") is not False for row in labels):
                raise ValueError("primary proxy labels must not read the sealed condition key")
        checkpoints = [torch.load(path, map_location="cpu", weights_only=False) for path in args.checkpoint]
        checkpoint_by_layer_seed = {(int(cp["layer"]), int(cp["seed"])): cp for cp in checkpoints}
        if len(checkpoint_by_layer_seed) != len(checkpoints):
            raise ValueError("checkpoint layer/seed pairs must be unique")
        families = [row for path in args.feature_families for row in read_jsonl(path)]
        family_ids = [str(row.get("feature_family_id", "")) for row in families]
        if not all(family_ids) or len(set(family_ids)) != len(family_ids):
            raise ValueError("feature family IDs must be nonempty and unique")
        if any(not row.get("stable_two_of_three") or int(row.get("seed_count", 0)) < 2 for row in families):
            raise ValueError("feature family input contains a nonstable family")

        outputs = capture_summary.get("outputs", {})
        vectors_by_layer = outputs.get("activation_vectors_by_layer", {})
        index_by_layer = outputs.get("self_mode_vector_index_by_layer", {})
        layers = sorted({int(row["layer"]) for row in families})
        score_rows: list[dict[str, Any]] = []
        trajectory_rows: list[dict[str, Any]] = []
        trajectory_details: list[dict[str, Any]] = []
        layer_input_fingerprints: list[dict[str, Any]] = []
        for layer in layers:
            raw_vector_path = vectors_by_layer.get(str(layer))
            raw_index_path = index_by_layer.get(str(layer))
            if not raw_vector_path or not raw_index_path:
                raise FileNotFoundError(f"capture summary does not name outputs for layer {layer}")
            vector_path = _resolve(str(raw_vector_path))
            index_path = _resolve(str(raw_index_path))
            if not vector_path.exists() or not index_path.exists():
                raise FileNotFoundError(f"capture outputs are missing for layer {layer}")
            layer_input_fingerprints.append(
                {
                    "layer": layer,
                    "activation_vectors": str(vector_path),
                    "activation_vectors_sha256": file_sha256(vector_path),
                    "activation_index": str(index_path),
                    "activation_index_sha256": file_sha256(index_path),
                }
            )
            vectors = np.load(vector_path, mmap_mode="r")
            index_rows = read_jsonl(index_path)
            if vectors.shape[0] != len(index_rows):
                raise ValueError(f"layer {layer}: activation/index row count mismatch")
            rows = merge_activation_labels(index_rows, labels)
            mixer_types = {str(row.get("mixer_type", "unknown")) for row in rows}
            if len(mixer_types) != 1:
                raise ValueError(f"layer {layer}: mixer type must be constant")
            seeds = sorted(seed for checkpoint_layer, seed in checkpoint_by_layer_seed if checkpoint_layer == layer)
            codes_by_seed = {
                seed: topk_codes(np.asarray(vectors, dtype=np.float32), checkpoint_by_layer_seed[(layer, seed)])
                for seed in seeds
            }
            for family in [row for row in families if int(row["layer"]) == layer]:
                values, activation_prevalence = family_activation(family, codes_by_seed, rows)
                trajectory, details = family_trajectory_metrics(
                    values,
                    rows,
                    permutations=args.permutations,
                    seed=args.permutation_seed + int(hashlib_sha(family["feature_family_id"]), 16) + 50_000_000,
                )
                trajectory_rows.append(
                    {
                        "run_id": args.run_id,
                        "feature_family_id": family["feature_family_id"],
                        "layer": layer,
                        "mixer_type": next(iter(mixer_types)),
                        **trajectory,
                        "claim_boundary": CLAIM_BOUNDARY,
                    }
                )
                trajectory_details.extend(
                    {
                        "run_id": args.run_id,
                        "feature_family_id": family["feature_family_id"],
                        "layer": layer,
                        "mixer_type": next(iter(mixer_types)),
                        **detail,
                    }
                    for detail in details
                )
                axis_rows = score_family_axes(
                    values,
                    rows,
                    permutations=args.permutations,
                    seed=args.permutation_seed + int(hashlib_sha(family["feature_family_id"]), 16),
                    min_rows=args.min_rows,
                )
                for axis_row in axis_rows:
                    score_rows.append(
                        {
                            "run_id": args.run_id,
                            "feature_family_id": family["feature_family_id"],
                            "layer": layer,
                            "mixer_type": next(iter(mixer_types)),
                            "family_members": list(family["members"]),
                            "family_seed_count": int(family["seed_count"]),
                            "mean_decoder_cosine": float(family["mean_decoder_cosine"]),
                            "mean_activation_correlation": float(family["mean_activation_correlation"]),
                            "activation_prevalence": activation_prevalence,
                            **axis_row,
                            "claim_boundary": CLAIM_BOUNDARY,
                        }
                    )
            append_event(events_path, {"event": "layer_scored", "layer": layer, "family_count": sum(int(row["layer"]) == layer for row in families)})

        apply_contextual_role_state_trajectory_gate(
            score_rows,
            trajectory_rows,
            q_threshold=args.q_threshold,
            discovery_effect_threshold=args.discovery_effect_threshold,
            heldout_effect_threshold=args.heldout_effect_threshold,
        )
        assign_q_and_status(
            score_rows,
            q_threshold=args.q_threshold,
            discovery_effect_threshold=args.discovery_effect_threshold,
            heldout_effect_threshold=args.heldout_effect_threshold,
            auc_threshold=args.auc_threshold,
        )
        if args.label_status == "primary_model_proxy":
            seal_primary_proxy_promotions(score_rows)
        trajectory_q = bh_q_values([float(row["within_trajectory_permutation_p"]) for row in trajectory_rows])
        for row, q_value in zip(trajectory_rows, trajectory_q, strict=True):
            row["within_trajectory_permutation_q"] = float(q_value)
        score_rows.sort(key=lambda row: (row["promotion_status"], row["layer"], row["axis"], -abs(float(row["discovery"]["effect"]))))
        primary_proxy_signals = [
            row for row in score_rows
            if args.label_status == "primary_model_proxy"
            and row.get("pre_proxy_seal_promotion_status")
            in {"validation_candidate_confirmation_sealed", "vpd_audit_candidate"}
        ]
        validation_candidates = [row for row in score_rows if row["promotion_status"] in {"validation_candidate_confirmation_sealed", "vpd_audit_candidate"}]
        vpd_candidates = [vpd_candidate_row(row) for row in score_rows if row["promotion_status"] == "vpd_audit_candidate"]
        scores_path = args.out_dir / "family_axis_scores.jsonl"
        primary_proxy_path = args.out_dir / "primary_proxy_signals.jsonl"
        validation_path = args.out_dir / "validation_candidates.jsonl"
        vpd_path = args.out_dir / "vpd_audit_candidates.jsonl"
        trajectory_path = args.out_dir / "family_trajectory_scores.jsonl"
        trajectory_detail_path = args.out_dir / "family_trajectory_details.jsonl"
        write_jsonl(scores_path, score_rows)
        write_jsonl(primary_proxy_path, primary_proxy_signals)
        write_jsonl(validation_path, validation_candidates)
        write_jsonl(vpd_path, vpd_candidates)
        write_jsonl(trajectory_path, trajectory_rows)
        write_jsonl(trajectory_detail_path, trajectory_details)
        write_json(
            summary_path,
            {
                "run_id": args.run_id,
                "status": "completed",
                "generated_at_utc": utc_now(),
                "capture_summary": str(args.capture_summary),
                "label_sidecar": str(args.label_sidecar),
                "layers": layers,
                "stable_family_count": len(families),
                "family_axis_score_count": len(score_rows),
                "validation_candidate_count": len(validation_candidates),
                "vpd_audit_candidate_count": len(vpd_candidates),
                "primary_proxy_signal_count": len(primary_proxy_signals),
                "family_trajectory_score_count": len(trajectory_rows),
                "trajectory_detail_count": len(trajectory_details),
                "promotion_status_counts": dict(sorted(Counter(row["promotion_status"] for row in score_rows).items())),
                "permutations": args.permutations,
                "permutation_seed": args.permutation_seed,
                "q_threshold": args.q_threshold,
                "discovery_effect_threshold": args.discovery_effect_threshold,
                "heldout_effect_threshold": args.heldout_effect_threshold,
                "auc_threshold": args.auc_threshold,
                "labels_used_in_sae_training": False,
                "label_status": args.label_status,
                "human_calibration_complete": args.label_status == "final_human_calibrated",
                "condition_key_read": args.label_status == "final_human_calibrated",
                "primary_proxy_promotion_sealed": args.label_status == "primary_model_proxy",
                "requires_cross_seed_stable_family": True,
                "requires_validation_and_confirmation_for_vpd_export": True,
                "requires_nonterminal_control": True,
                "vpd_intervention_completed": False,
                "checkpoint_sha256": [{"path": str(path), "sha256": file_sha256(path)} for path in args.checkpoint],
                "input_sha256": {
                    "capture_summary": file_sha256(args.capture_summary),
                    "label_sidecar": file_sha256(args.label_sidecar),
                    "feature_families": [
                        {"path": str(path), "sha256": file_sha256(path)} for path in args.feature_families
                    ],
                },
                "layer_input_fingerprints": layer_input_fingerprints,
                "claim_boundary": CLAIM_BOUNDARY,
                "outputs": {
                    "family_axis_scores": str(scores_path),
                    "primary_proxy_signals": str(primary_proxy_path),
                    "validation_candidates": str(validation_path),
                    "vpd_audit_candidates": str(vpd_path),
                    "family_trajectory_scores": str(trajectory_path),
                    "family_trajectory_details": str(trajectory_detail_path),
                    "summary": str(summary_path),
                    "events": str(events_path),
                },
            },
        )
        append_event(events_path, {"event": "complete", "vpd_audit_candidate_count": len(vpd_candidates)})
        return 0
    except BaseException as exc:
        write_json(
            summary_path,
            {
                "run_id": args.run_id,
                "status": "failed",
                "generated_at_utc": utc_now(),
                "error_type": type(exc).__name__,
                "error": str(exc),
                "claim_boundary": "Recruitment SAE scoring failed before any feature or VPD candidate claim.",
            },
        )
        append_event(events_path, {"event": "failed", "error_type": type(exc).__name__, "error": str(exc)})
        return 1
    finally:
        gc.collect()
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()


def hashlib_sha(value: str) -> str:
    import hashlib

    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:8]


if __name__ == "__main__":
    raise SystemExit(main())
