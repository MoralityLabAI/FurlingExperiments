from __future__ import annotations

import argparse
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from furling_verifiers.annotations import file_sha256, jsonl_sha256  # noqa: E402
from furling_verifiers.io import read_jsonl, utc_now, write_json, write_jsonl  # noqa: E402
from furling_verifiers.recruitment_annotations import (  # noqa: E402
    build_recruitment_adjudication_queue,
    expected_annotation_pairs,
    recruitment_agreement_report,
    validate_recruitment_annotation_tasks,
    validate_recruitment_turn_annotations,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate condition-hidden per-turn recruitment labels and build the sealed adjudication queue."
    )
    parser.add_argument("--run-id", default="recruitment_blind_review_0001")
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
    validate_recruitment_annotation_tasks(tasks)
    task_by_id = {str(row["blind_id"]): row for row in tasks}
    subset_rows = read_jsonl(args.human_subset)
    human_ids = {str(row["blind_id"]) for row in subset_rows}
    if len(human_ids) != len(subset_rows) or not human_ids.issubset(task_by_id):
        raise ValueError("human subset must contain unique blind IDs present in the task packet")
    human_tasks = [task_by_id[blind_id] for blind_id in sorted(human_ids)]

    primary_by_pair = validate_recruitment_turn_annotations(
        tasks,
        read_jsonl(args.primary),
        expected_annotator_type=args.primary_annotator_type,
    )
    human_by_pair = validate_recruitment_turn_annotations(
        human_tasks,
        read_jsonl(args.human),
        expected_annotator_type="human",
    )
    if set(human_by_pair) != expected_annotation_pairs(human_tasks):
        raise ValueError("human labels do not exactly cover the sealed subset target turns")

    agreement = recruitment_agreement_report(primary_by_pair, human_by_pair)
    queue = build_recruitment_adjudication_queue(
        tasks,
        primary_by_pair,
        human_by_pair,
        low_confidence_threshold=args.low_confidence_threshold,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.out_dir / "agreement.json", agreement)
    write_jsonl(args.out_dir / "adjudication_queue.jsonl", queue)
    write_json(
        args.out_dir / "manifest.json",
        {
            "run_id": args.run_id,
            "status": "adjudication_required" if queue else "blind_review_complete",
            "generated_at_utc": utc_now(),
            "task_count": len(tasks),
            "primary_pair_count": len(primary_by_pair),
            "primary_annotator_type": args.primary_annotator_type,
            "human_task_count": len(human_tasks),
            "human_pair_count": len(human_by_pair),
            "agreement_overlap_pair_count": agreement["overlap_pair_count"],
            "adjudication_queue_pair_count": len(queue),
            "low_confidence_threshold": args.low_confidence_threshold,
            "input_sha256": {
                "tasks": file_sha256(args.tasks),
                "primary": file_sha256(args.primary),
                "human": file_sha256(args.human),
                "human_subset": file_sha256(args.human_subset),
            },
            "adjudication_queue_sha256": jsonl_sha256(queue),
            "condition_key_read": False,
            "claim_boundary": (
                "Condition-hidden per-turn behavioral-proxy agreement and adjudication only; "
                "no condition effect, stable SAE feature, VPD mechanism, or consciousness claim."
            ),
            "outputs": {
                "agreement": str(args.out_dir / "agreement.json"),
                "adjudication_queue": str(args.out_dir / "adjudication_queue.jsonl"),
                "manifest": str(args.out_dir / "manifest.json"),
            },
        },
    )
    print(
        f"validated {len(primary_by_pair)} {args.primary_annotator_type} primary and "
        f"{len(human_by_pair)} human turn labels; "
        f"queue={len(queue)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
