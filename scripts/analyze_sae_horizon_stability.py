from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from furling_verifiers.io import read_json, read_jsonl, utc_now, write_json, write_jsonl  # noqa: E402


CLAIM_BOUNDARY = (
    "Label-free SAE horizon sensitivity over cross-seed feature matches. Persistence is a reconstruction "
    "and reproducibility property, not feature semantics, behavioral causality, a VPD result, selfhood, "
    "or consciousness evidence."
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare cross-seed SAE feature families across training horizons.")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--stability-dir", type=Path, action="append", required=True)
    parser.add_argument("--anchor-step", type=int, default=1000)
    parser.add_argument("--out-dir", type=Path, required=True)
    return parser.parse_args()


def _family_members(rows: list[dict[str, Any]]) -> list[frozenset[str]]:
    families: list[frozenset[str]] = []
    for row in rows:
        members = frozenset(str(member) for member in row.get("members", []))
        if len(members) < 2:
            raise ValueError("every stable family must contain at least two members")
        seeds = [member.split("_", 1)[0] for member in members]
        if len(seeds) != len(set(seeds)):
            raise ValueError("stable family contains duplicate seed membership")
        families.append(members)
    if len(families) != len(set(families)):
        raise ValueError("duplicate stable family membership sets")
    return families


def _best_overlap(anchor: frozenset[str], candidates: list[frozenset[str]]) -> tuple[float, frozenset[str]]:
    if not candidates:
        return 0.0, frozenset()
    ranked = sorted(
        (
            (len(anchor & candidate) / len(anchor | candidate), candidate)
            for candidate in candidates
        ),
        key=lambda item: (-item[0], sorted(item[1])),
    )
    return ranked[0]


def _pair_key(row: dict[str, Any]) -> tuple[str, str]:
    left = f"seed{int(row['left_seed'])}_f{int(row['left_feature']):04d}"
    right = f"seed{int(row['right_seed'])}_f{int(row['right_feature']):04d}"
    return tuple(sorted((left, right)))


def main() -> int:
    args = parse_args()
    if len(args.stability_dir) < 2:
        raise ValueError("at least two stability directories are required")
    by_step: dict[int, dict[str, Any]] = {}
    signatures: set[tuple[Any, ...]] = set()
    for directory in args.stability_dir:
        summary = read_json(directory / "summary.json")
        if summary.get("status") != "completed":
            raise ValueError(f"stability run is not complete: {directory}")
        step = int(summary["checkpoint_step"])
        if step in by_step:
            raise ValueError(f"duplicate checkpoint step: {step}")
        families = read_jsonl(directory / "feature_families.jsonl")
        pairs = read_jsonl(directory / "pairwise_matches.jsonl")
        family_members = _family_members(families)
        pair_keys = {_pair_key(row) for row in pairs}
        if len(pair_keys) != len(pairs):
            raise ValueError(f"duplicate pairwise match at step {step}")
        signature = (
            int(summary["layer"]),
            tuple(int(seed) for seed in summary["seeds"]),
            int(summary["split_seed"]),
            int(summary["validation_group_count"]),
            int(summary["validation_rows"]),
            int(summary["dictionary_size"]),
            int(summary["top_k"]),
            float(summary["cosine_threshold"]),
            float(summary["correlation_threshold"]),
        )
        signatures.add(signature)
        by_step[step] = {
            "directory": str(directory),
            "summary": summary,
            "families": families,
            "family_members": family_members,
            "pair_keys": pair_keys,
        }
    if len(signatures) != 1:
        raise ValueError("stability runs do not share one layer, split, dictionary, and threshold configuration")
    if args.anchor_step not in by_step:
        raise ValueError("anchor step is missing from the supplied stability runs")

    steps = sorted(by_step)
    forward_steps = [step for step in steps if step >= args.anchor_step]
    anchor_rows = by_step[args.anchor_step]["families"]
    trajectories: list[dict[str, Any]] = []
    for row, anchor in zip(anchor_rows, by_step[args.anchor_step]["family_members"], strict=True):
        horizons: list[dict[str, Any]] = []
        for step in steps:
            jaccard, matched = _best_overlap(anchor, by_step[step]["family_members"])
            horizons.append(
                {
                    "step": step,
                    "best_jaccard": round(jaccard, 8),
                    "best_members": sorted(matched),
                    "exact_match": matched == anchor,
                }
            )
        forward = [item for item in horizons if int(item["step"]) in forward_steps]
        trajectories.append(
            {
                "run_id": args.run_id,
                "anchor_step": args.anchor_step,
                "feature_family_id": row["feature_family_id"],
                "anchor_members": sorted(anchor),
                "anchor_seed_count": int(row["seed_count"]),
                "horizons": horizons,
                "forward_min_best_jaccard": min(float(item["best_jaccard"]) for item in forward),
                "forward_persistent_two_thirds": all(float(item["best_jaccard"]) >= (2.0 / 3.0) for item in forward),
                "forward_exact_horizon_count": sum(bool(item["exact_match"]) for item in forward),
                "claim_boundary": CLAIM_BOUNDARY,
            }
        )

    common_forward_pairs = set.intersection(*(by_step[step]["pair_keys"] for step in forward_steps))
    horizon_rows = []
    for step in steps:
        families = by_step[step]["families"]
        summary = by_step[step]["summary"]
        horizon_rows.append(
            {
                "step": step,
                "pairwise_match_count": int(summary["pairwise_match_count"]),
                "stable_family_count": int(summary["stable_family_count"]),
                "two_seed_family_count": sum(int(row["seed_count"]) == 2 for row in families),
                "three_seed_family_count": sum(int(row["seed_count"]) == 3 for row in families),
                "ambiguous_component_count": int(summary["ambiguous_component_count"]),
            }
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    trajectory_path = args.out_dir / "anchor_family_trajectories.jsonl"
    summary_path = args.out_dir / "summary.json"
    write_jsonl(trajectory_path, trajectories)
    write_json(
        summary_path,
        {
            "run_id": args.run_id,
            "status": "completed",
            "generated_at_utc": utc_now(),
            "anchor_step": args.anchor_step,
            "steps": steps,
            "forward_steps": forward_steps,
            "horizons": horizon_rows,
            "anchor_family_count": len(trajectories),
            "anchor_three_seed_family_count": sum(int(row["anchor_seed_count"]) == 3 for row in trajectories),
            "forward_persistent_two_thirds_count": sum(bool(row["forward_persistent_two_thirds"]) for row in trajectories),
            "forward_exact_all_horizons_count": sum(
                int(row["forward_exact_horizon_count"]) == len(forward_steps) for row in trajectories
            ),
            "pairwise_matches_present_at_anchor_and_all_later_horizons": len(common_forward_pairs),
            "selection_policy": (
                "Step 1000 remains the primary label-free horizon selected before semantic scoring; later horizons "
                "are sensitivity analyses and cannot replace it based on downstream effect size."
            ),
            "claim_boundary": CLAIM_BOUNDARY,
            "outputs": {
                "anchor_family_trajectories": str(trajectory_path),
                "summary": str(summary_path),
            },
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
