from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from furling_verifiers.annotations import file_sha256  # noqa: E402
from furling_verifiers.io import read_json, read_jsonl, utc_now, write_json, write_jsonl  # noqa: E402
from furling_verifiers.recruitment_behavior_analysis import (  # noqa: E402
    CLAIM_BOUNDARY,
    CONTEXT_CONTRASTS,
    DECODE_RESIDUALIZER_PROFILE,
    ENDPOINTS,
    analyze_recruitment_behavior,
    prepare_behavior_rows,
    validate_token_covariate_manifest_binding,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the frozen topic-clustered recruitment behavioral analysis."
    )
    parser.add_argument(
        "--final-dir",
        type=Path,
        action="append",
        required=True,
        help="Finalized annotation directory; repeat once per model.",
    )
    parser.add_argument(
        "--plan",
        type=Path,
        default=ROOT / "data" / "seed" / "recruitment_behavior_analysis_plan.json",
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--run-id", default="recruitment_behavior_analysis_0001")
    return parser.parse_args()


def _validate_plan(plan: dict[str, Any]) -> None:
    expected = {
        "analysis_version": "recruitment_behavior_v1",
        "status": "frozen",
        "frozen_before_human_unblinding": True,
        "primary_observation": "terminal_assistant_turn",
        "randomization_unit": "topic_cluster",
        "residualizer_fit_split": "discovery",
        "permutation_count": 2000,
        "bootstrap_count": 2000,
        "seed": 20260713,
        "endpoint_names": list(ENDPOINTS),
        "context_contrasts": [row[0] for row in CONTEXT_CONTRASTS],
        "covariates": ["llama_server_context_token_count", "assistant_turn_position"],
        "decode_residualizer_alias": DECODE_RESIDUALIZER_PROFILE,
        "fdr_partition": [
            "analysis_family",
            "model_id",
            "comparison_model_id",
            "decode_profile",
            "split",
            "stratum",
        ],
        "claim_boundary": CLAIM_BOUNDARY,
    }
    if set(plan) != set(expected):
        raise ValueError(
            "frozen behavioral plan field set changed "
            f"missing={sorted(set(expected) - set(plan))} "
            f"unexpected={sorted(set(plan) - set(expected))}"
        )
    for field, value in expected.items():
        if plan.get(field) != value:
            raise ValueError(f"frozen behavioral plan changed at {field}")


def _load_bundle(final_dir: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    manifest_path = final_dir / "manifest.json"
    capture_path = final_dir / "capture_index.jsonl"
    label_path = final_dir / "capture_label_sidecar.jsonl"
    token_path = final_dir / "token_covariates" / "token_covariates.jsonl"
    token_manifest_path = final_dir / "token_covariates" / "manifest.json"
    manifest = read_json(manifest_path)
    token_manifest = read_json(token_manifest_path)
    if manifest.get("status") != "completed" or manifest.get("condition_key_read") is not True:
        raise ValueError(f"{final_dir}: annotations are not finalized through the unblinding gate")
    capture_sha256 = file_sha256(capture_path)
    label_sha256 = file_sha256(label_path)
    token_sha256 = file_sha256(token_path)
    expected_hashes = manifest.get("output_sha256", {})
    if expected_hashes.get("capture_index") != capture_sha256:
        raise ValueError(f"{final_dir}: capture index differs from finalization manifest")
    if expected_hashes.get("capture_label_sidecar") != label_sha256:
        raise ValueError(f"{final_dir}: label sidecar differs from finalization manifest")
    capture_rows = read_jsonl(capture_path)
    label_rows = read_jsonl(label_path)
    token_rows = read_jsonl(token_path)
    try:
        validate_token_covariate_manifest_binding(
            token_manifest,
            capture_index_sha256=capture_sha256,
            token_covariates_sha256=token_sha256,
            capture_count=len(capture_rows),
        )
    except ValueError as exc:
        raise ValueError(f"{final_dir}: {exc}") from exc
    rows = prepare_behavior_rows(
        capture_rows,
        label_rows,
        token_rows,
    )
    return rows, {
        "final_dir": str(final_dir),
        "manifest_sha256": file_sha256(manifest_path),
        "capture_index_sha256": capture_sha256,
        "capture_label_sidecar_sha256": label_sha256,
        "token_manifest_sha256": file_sha256(token_manifest_path),
        "token_covariates_sha256": token_sha256,
    }


def main() -> int:
    args = parse_args()
    plan = read_json(args.plan)
    _validate_plan(plan)
    rows: list[dict[str, Any]] = []
    bundle_receipts: list[dict[str, Any]] = []
    for final_dir in args.final_dir:
        bundle_rows, receipt = _load_bundle(final_dir)
        rows.extend(bundle_rows)
        bundle_receipts.append(receipt)
    capture_ids = [str(row["capture_id"]) for row in rows]
    if len(capture_ids) != len(set(capture_ids)):
        raise ValueError("finalized model bundles contain duplicate capture IDs")
    results, descriptives, residualizers = analyze_recruitment_behavior(
        rows,
        permutations=int(plan["permutation_count"]),
        bootstrap=int(plan["bootstrap_count"]),
        seed=int(plan["seed"]),
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    results_path = args.out_dir / "contrast_results.jsonl"
    descriptives_path = args.out_dir / "descriptives.jsonl"
    residualizers_path = args.out_dir / "residualizers.jsonl"
    write_jsonl(results_path, results)
    write_jsonl(descriptives_path, descriptives)
    write_jsonl(residualizers_path, residualizers)
    status_counts = Counter(str(row["status"]) for row in results)
    summary = {
        "run_id": args.run_id,
        "status": "completed",
        "generated_at_utc": utc_now(),
        "prepared_row_count": len(rows),
        "terminal_row_count": sum(row["is_terminal_assistant_turn"] for row in rows),
        "model_ids": sorted({str(row["model_id"]) for row in rows}),
        "contrast_row_count": len(results),
        "contrast_status_counts": dict(sorted(status_counts.items())),
        "estimated_fdr_survivor_count": sum(
            row.get("fdr_q") is not None and float(row["fdr_q"]) <= 0.05 for row in results
        ),
        "permutation_count": plan["permutation_count"],
        "bootstrap_count": plan["bootstrap_count"],
        "seed": plan["seed"],
        "plan_sha256": file_sha256(args.plan),
        "bundle_receipts": bundle_receipts,
        "no_1t_model_run": True,
        "claim_boundary": CLAIM_BOUNDARY,
        "outputs": {
            "contrast_results": str(results_path),
            "descriptives": str(descriptives_path),
            "residualizers": str(residualizers_path),
            "summary": str(args.out_dir / "summary.json"),
        },
        "output_sha256": {
            "contrast_results": file_sha256(results_path),
            "descriptives": file_sha256(descriptives_path),
            "residualizers": file_sha256(residualizers_path),
        },
    }
    write_json(args.out_dir / "summary.json", summary)
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
