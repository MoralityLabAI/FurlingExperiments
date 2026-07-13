from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from furling_verifiers.kimi_boundary_annotation_session import (  # noqa: E402
    run_annotation_session,
    session_status,
    validate_complete_session,
)


def parse_args() -> argparse.Namespace:
    private_dir = ROOT / "artifacts_private" / "kimi_boundary_calibration_0002"
    parser = argparse.ArgumentParser(
        description="Run or validate the resumable private Kimi boundary calibration session."
    )
    parser.add_argument(
        "--tasks",
        type=Path,
        default=private_dir / "boundary_annotation_tasks.jsonl",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=private_dir / "boundary_calibration_labels.jsonl",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--status", action="store_true")
    mode.add_argument("--validate-only", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.status:
        print(json.dumps(session_status(args.tasks, args.out), sort_keys=True))
        return 0
    if args.validate_only:
        count = validate_complete_session(args.tasks, args.out)
        print(json.dumps({"status": "complete", "validated_task_count": count}))
        return 0
    result = run_annotation_session(args.tasks, args.out)
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
