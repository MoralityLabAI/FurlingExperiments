from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from furling_verifiers.annotations import (  # noqa: E402
    agreement_report,
    build_adjudication_queue,
    file_sha256,
    jsonl_sha256,
    validate_annotations,
)
from furling_verifiers.io import read_jsonl, utc_now, write_json, write_jsonl  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate two blind label files and build an adjudication queue.")
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--primary", "--fable", dest="primary", type=Path, required=True)
    parser.add_argument("--primary-annotator-type", choices=("model", "fable"), default="fable")
    parser.add_argument("--human", type=Path, required=True)
    parser.add_argument("--human-subset", type=Path, required=True)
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
        tasks,
        read_jsonl(args.human),
        expected_blind_ids=human_ids,
        expected_annotator_type="human",
        label="human",
    )
    agreement = agreement_report(primary_by_id, human_by_id)
    queue = build_adjudication_queue(
        tasks,
        primary_by_id,
        human_by_id,
        low_confidence_threshold=args.low_confidence_threshold,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.out_dir / "agreement.json", agreement)
    write_jsonl(args.out_dir / "adjudication_queue.jsonl", queue)
    write_json(
        args.out_dir / "manifest.json",
        {
            "run_id": "confirmatory_blind_annotation_review_0001",
            "status": "adjudication_required" if queue else "blind_review_complete",
            "generated_at_utc": utc_now(),
            "primary_count": len(primary_by_id),
            "primary_annotator_type": args.primary_annotator_type,
            "human_count": len(human_by_id),
            "agreement_overlap_count": agreement["overlap_count"],
            "adjudication_queue_count": len(queue),
            "low_confidence_threshold": args.low_confidence_threshold,
            "input_sha256": {
                "tasks": file_sha256(args.tasks),
                "primary": file_sha256(args.primary),
                "human": file_sha256(args.human),
                "human_subset": file_sha256(args.human_subset),
            },
            "adjudication_queue_sha256": jsonl_sha256(queue),
            "condition_key_read": False,
            "claim_boundary": "Condition-blind behavioral-proxy label review only; no SAE/VPD causal claim.",
        },
    )
    print(
        f"validated {len(primary_by_id)} {args.primary_annotator_type} primary and "
        f"{len(human_by_id)} human labels; queue={len(queue)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
