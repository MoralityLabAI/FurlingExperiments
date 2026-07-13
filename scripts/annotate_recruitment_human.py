from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from furling_verifiers.human_annotation_session import (  # noqa: E402
    run_annotation_session,
    session_status,
    validate_complete_session,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run or validate a resumable condition-hidden human recruitment annotation session."
    )
    parser.add_argument(
        "--tasks",
        type=Path,
        default=ROOT
        / "artifacts"
        / "recruitment_human_double_label_0001"
        / "annotation_tasks.jsonl",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "annotations" / "recruitment_human.jsonl",
    )
    parser.add_argument("--annotator-id", default="human_blind_01")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--status", action="store_true")
    mode.add_argument("--validate-only", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.status:
        print(json.dumps(session_status(args.tasks, args.out, args.annotator_id), sort_keys=True))
        return 0
    if args.validate_only:
        count = validate_complete_session(args.tasks, args.out, args.annotator_id)
        print(json.dumps({"status": "complete", "validated_target_count": count}))
        return 0
    result = run_annotation_session(args.tasks, args.out, args.annotator_id)
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
