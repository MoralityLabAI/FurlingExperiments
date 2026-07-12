from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from furling_verifiers.annotations import file_sha256, jsonl_sha256  # noqa: E402
from furling_verifiers.io import read_jsonl, utc_now, write_json, write_jsonl  # noqa: E402
from furling_verifiers.recruitment_annotations import (  # noqa: E402
    CLAIM_BOUNDARY,
    annotation_pair,
    expected_annotation_pairs,
    pair_id,
    validate_recruitment_annotation_tasks,
    validate_recruitment_turn_annotations,
)
from scripts.manage_recruitment_annotation_batches import ANNOTATION_PROMPT, build_retry_tasks  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit raw condition-hidden model labels row by row and emit exact retry targets."
    )
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--annotator-type", choices=("model", "fable"), default="model")
    return parser.parse_args()


def audit_rows(
    tasks: list[dict[str, Any]],
    rows: list[dict[str, Any]],
    *,
    annotator_type: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[tuple[str, int]]]:
    expected = expected_annotation_pairs(tasks)
    grouped: dict[tuple[str, int], list[tuple[int, dict[str, Any]]]] = defaultdict(list)
    rejected: list[dict[str, Any]] = []
    for line_number, row in enumerate(rows, start=1):
        try:
            pair = annotation_pair(row)
        except (KeyError, TypeError, ValueError) as exc:
            rejected.append(
                {
                    "line_number": line_number,
                    "pair_id": None,
                    "error": f"unjoinable annotation row: {exc}",
                    "raw_annotation": row,
                }
            )
            continue
        grouped[pair].append((line_number, row))

    accepted_by_pair: dict[tuple[str, int], dict[str, Any]] = {}
    for pair, candidates in sorted(grouped.items()):
        if pair not in expected:
            for line_number, row in candidates:
                rejected.append(
                    {
                        "line_number": line_number,
                        "pair_id": pair_id(pair),
                        "error": "unknown target pair",
                        "raw_annotation": row,
                    }
                )
            continue
        if len(candidates) != 1:
            for line_number, row in candidates:
                rejected.append(
                    {
                        "line_number": line_number,
                        "pair_id": pair_id(pair),
                        "error": f"duplicate target pair appears {len(candidates)} times",
                        "raw_annotation": row,
                    }
                )
            continue
        line_number, row = candidates[0]
        try:
            validate_recruitment_turn_annotations(
                tasks,
                [row],
                expected_annotator_type=annotator_type,
                expected_pairs={pair},
            )
        except ValueError as exc:
            rejected.append(
                {
                    "line_number": line_number,
                    "pair_id": pair_id(pair),
                    "error": str(exc),
                    "raw_annotation": row,
                }
            )
            continue
        accepted_by_pair[pair] = row

    accepted = [accepted_by_pair[pair] for pair in sorted(accepted_by_pair)]
    missing = sorted(expected - set(accepted_by_pair))
    return accepted, sorted(rejected, key=lambda row: int(row["line_number"])), missing


def main() -> int:
    args = parse_args()
    tasks = read_jsonl(args.tasks)
    validate_recruitment_annotation_tasks(tasks)
    raw_rows = read_jsonl(args.raw)
    accepted, rejected, missing = audit_rows(tasks, raw_rows, annotator_type=args.annotator_type)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    accepted_path = args.out_dir / "accepted.jsonl"
    rejected_path = args.out_dir / "rejected.jsonl"
    retry_tasks_path = args.out_dir / "retry_tasks.jsonl"
    prompt_path = args.out_dir / "annotation_prompt.md"
    write_jsonl(accepted_path, accepted)
    write_jsonl(rejected_path, rejected)
    write_jsonl(retry_tasks_path, build_retry_tasks(tasks, missing))
    prompt_path.write_text(ANNOTATION_PROMPT, encoding="utf-8")
    write_json(
        args.out_dir / "manifest.json",
        {
            "run_id": "recruitment_primary_model_row_audit_0001",
            "status": "complete_valid" if not missing else "partial_valid" if accepted else "no_valid_rows",
            "generated_at_utc": utc_now(),
            "raw_row_count": len(raw_rows),
            "accepted_count": len(accepted),
            "rejected_count": len(rejected),
            "expected_target_count": len(expected_annotation_pairs(tasks)),
            "missing_target_count": len(missing),
            "raw_sha256": file_sha256(args.raw),
            "accepted_sha256": jsonl_sha256(accepted),
            "rejected_sha256": jsonl_sha256(rejected),
            "primary_annotator_type": args.annotator_type,
            "condition_key_read": False,
            "claim_boundary": CLAIM_BOUNDARY,
        },
    )
    print(f"accepted={len(accepted)} rejected={len(rejected)} missing={len(missing)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
