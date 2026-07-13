from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from furling_verifiers.recruitment_adjudication_session import (  # noqa: E402
    run_adjudication_session,
    session_status,
    validate_complete_session,
)


def parse_args() -> argparse.Namespace:
    pilot_dir = ROOT / "artifacts" / "qwen08b_recruitment_pilot_v2"
    parser = argparse.ArgumentParser(
        description="Run or validate resumable condition-hidden recruitment adjudication."
    )
    parser.add_argument(
        "--tasks",
        type=Path,
        default=pilot_dir / "blind_annotations" / "fable_tasks.jsonl",
    )
    parser.add_argument(
        "--queue",
        type=Path,
        default=pilot_dir / "annotation_review" / "adjudication_queue.jsonl",
    )
    parser.add_argument(
        "--review-manifest",
        type=Path,
        default=pilot_dir / "annotation_review" / "manifest.json",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "annotations" / "recruitment_adjudicated.jsonl",
    )
    parser.add_argument("--adjudicator-id", default="blind_adjudicator_01")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--status", action="store_true")
    mode.add_argument("--validate-only", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.status:
        required = (args.tasks, args.queue, args.review_manifest)
        missing = [str(path) for path in required if not path.exists()]
        if missing:
            print(
                json.dumps(
                    {
                        "status": "blocked",
                        "reason": "blind_review_artifacts_missing",
                        "missing_paths": missing,
                        "condition_key_read": False,
                    },
                    sort_keys=True,
                )
            )
            return 0
        print(
            json.dumps(
                session_status(
                    args.tasks,
                    args.queue,
                    args.out,
                    args.adjudicator_id,
                    args.review_manifest,
                ),
                sort_keys=True,
            )
        )
        return 0
    if args.validate_only:
        count = validate_complete_session(
            args.tasks,
            args.queue,
            args.out,
            args.adjudicator_id,
            args.review_manifest,
        )
        print(json.dumps({"status": "complete", "validated_pair_count": count}))
        return 0
    result = run_adjudication_session(
        args.tasks,
        args.queue,
        args.out,
        args.adjudicator_id,
        review_manifest_path=args.review_manifest,
    )
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
