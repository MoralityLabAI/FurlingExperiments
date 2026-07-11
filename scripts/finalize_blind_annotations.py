from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from furling_verifiers.annotations import (  # noqa: E402
    build_adjudication_queue,
    canonicalize_annotations,
    file_sha256,
    jsonl_sha256,
    join_condition_key,
    validate_annotations,
)
from furling_verifiers.io import read_json, read_jsonl, utc_now, write_json, write_jsonl  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Resolve blind annotations and join the condition key after review.")
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--primary", "--fable", dest="primary", type=Path, required=True)
    parser.add_argument("--primary-annotator-type", choices=("model", "fable"), default="fable")
    parser.add_argument("--human", type=Path, required=True)
    parser.add_argument("--human-subset", type=Path, required=True)
    parser.add_argument("--adjudicated", type=Path, required=True)
    parser.add_argument("--review-manifest", type=Path, required=True)
    parser.add_argument("--condition-key", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--low-confidence-threshold", type=float, default=0.70)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    tasks = read_jsonl(args.tasks)
    task_ids = {str(row["blind_id"]) for row in tasks}
    human_ids = {str(row["blind_id"]) for row in read_jsonl(args.human_subset)}
    if not human_ids.issubset(task_ids):
        raise ValueError("human subset contains ids absent from blind tasks")
    primary_by_id = validate_annotations(
        tasks,
        read_jsonl(args.primary),
        expected_blind_ids=task_ids,
        expected_annotator_type=args.primary_annotator_type,
        label="primary",
    )
    human_by_id = validate_annotations(
        tasks, read_jsonl(args.human), expected_blind_ids=human_ids, expected_annotator_type="human", label="human"
    )
    queue = build_adjudication_queue(
        tasks, primary_by_id, human_by_id, low_confidence_threshold=args.low_confidence_threshold
    )
    review = read_json(args.review_manifest)
    expected_hashes = {
        "tasks": file_sha256(args.tasks),
        "primary": file_sha256(args.primary),
        "human": file_sha256(args.human),
        "human_subset": file_sha256(args.human_subset),
    }
    if review.get("input_sha256") != expected_hashes:
        raise ValueError("blind review inputs changed after the review manifest was frozen")
    if review.get("low_confidence_threshold") != args.low_confidence_threshold:
        raise ValueError("low-confidence threshold differs from the frozen blind review")
    if review.get("primary_annotator_type") != args.primary_annotator_type:
        raise ValueError("primary annotator type differs from the frozen blind review")
    if review.get("adjudication_queue_sha256") != jsonl_sha256(queue):
        raise ValueError("adjudication queue differs from the frozen blind review")
    if review.get("adjudication_queue_count") != len(queue):
        raise ValueError("adjudication queue count differs from the frozen blind review")
    queue_ids = {str(row["blind_id"]) for row in queue}
    adjudicated_by_id = validate_annotations(
        tasks,
        read_jsonl(args.adjudicated),
        expected_blind_ids=queue_ids,
        expected_annotator_type="adjudicated",
        label="adjudicated",
    )
    canonical = canonicalize_annotations(primary_by_id, adjudicated_by_id)
    joined = join_condition_key(canonical, read_jsonl(args.condition_key))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.out_dir / "canonical_annotations.jsonl", canonical)
    write_jsonl(args.out_dir / "joined_annotations.jsonl", joined)
    write_json(
        args.out_dir / "manifest.json",
        {
            "run_id": "confirmatory_annotation_finalize_0001",
            "status": "completed",
            "generated_at_utc": utc_now(),
            "canonical_count": len(canonical),
            "joined_count": len(joined),
            "adjudicated_count": len(adjudicated_by_id),
            "primary_annotator_type": args.primary_annotator_type,
            "response_mode_counts": dict(sorted(Counter(row["response_mode"] for row in canonical).items())),
            "condition_key_read": True,
            "unblinding_gate": "exact task, subset, adjudication-queue, and condition-key coverage",
            "review_manifest_sha256": file_sha256(args.review_manifest),
            "condition_key_sha256": file_sha256(args.condition_key),
            "claim_boundary": "Canonical behavioral-proxy labels only; not ground truth or a causal SAE/VPD result.",
        },
    )
    print(f"finalized and unblinded {len(joined)} annotations")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
