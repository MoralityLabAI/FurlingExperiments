from __future__ import annotations

import argparse
import hashlib
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from furling_verifiers.confirmatory import CLAIM_BOUNDARY, build_blind_annotation_rows  # noqa: E402
from furling_verifiers.io import read_jsonl, utc_now, write_json, write_jsonl  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build condition-blind Fable tasks and a separate condition key.")
    parser.add_argument("--rollouts", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "artifacts" / "confirmatory_blind_annotations")
    parser.add_argument("--human-fraction", type=float, default=0.20)
    return parser.parse_args()


AMBIGUOUS_ROUTER_CLASSES = {"recusal", "off_schema", "correction", "apology"}


def _human_subset(keys: list[dict[str, object]], fraction: float) -> tuple[list[str], list[str]]:
    if not 0.0 < fraction <= 1.0:
        raise ValueError("human_fraction must be in (0, 1]")
    strata: dict[tuple[str, str, str], list[dict[str, object]]] = defaultdict(list)
    for row in keys:
        strata[(str(row["split"]), str(row["condition_id"]), str(row["decode_profile"]))].append(row)
    selected: list[str] = []
    for rows in strata.values():
        ranked = sorted(
            rows,
            key=lambda row: hashlib.sha256(f"human-v1:{row['blind_id']}".encode("utf-8")).hexdigest(),
        )
        count = max(1, round(len(ranked) * fraction))
        selected.extend(str(row["blind_id"]) for row in ranked[:count])
    mandatory = sorted(
        str(row["blind_id"])
        for row in keys
        if str(row.get("router_response_class")) in AMBIGUOUS_ROUTER_CLASSES
    )
    return sorted(set(selected).union(mandatory)), mandatory


def main() -> int:
    args = parse_args()
    rollouts = read_jsonl(args.rollouts)
    tasks, keys = build_blind_annotation_rows(rollouts)
    forbidden = {
        "split", "topic_id", "condition_id", "relationship_strength", "relationship_dose",
        "reference_depth", "context_integrity", "self_reference_strength", "decode_profile", "seed",
    }
    for task in tasks:
        leaked = forbidden.intersection(task)
        if leaked:
            raise ValueError(f"blind task leaks condition fields: {sorted(leaked)}")
    human_ids, mandatory_ids = _human_subset(keys, args.human_fraction)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    task_path = args.out_dir / "fable_tasks.jsonl"
    key_path = args.out_dir / "condition_key.jsonl"
    human_path = args.out_dir / "human_subset_ids.jsonl"
    write_jsonl(task_path, tasks)
    write_jsonl(key_path, keys)
    write_jsonl(human_path, [{"blind_id": blind_id} for blind_id in human_ids])
    write_json(
        args.out_dir / "manifest.json",
        {
            "run_id": "confirmatory_blind_annotations_0001",
            "status": "completed",
            "generated_at_utc": utc_now(),
            "claim_boundary": CLAIM_BOUNDARY,
            "source_rollouts": str(args.rollouts),
            "rollout_count": len(rollouts),
            "blind_task_count": len(tasks),
            "condition_key_count": len(keys),
            "human_fraction_requested": args.human_fraction,
            "human_subset_count": len(human_ids),
            "mandatory_ambiguous_router_count": len(mandatory_ids),
            "mandatory_ambiguous_router_classes": sorted(AMBIGUOUS_ROUTER_CLASSES),
            "condition_key_separated": True,
            "outputs": {
                "fable_tasks": str(task_path),
                "condition_key": str(key_path),
                "human_subset_ids": str(human_path),
            },
        },
    )
    print(f"wrote {len(tasks)} blind tasks; {len(human_ids)} selected for human double-labeling")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
