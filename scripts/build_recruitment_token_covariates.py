from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from furling_verifiers.annotations import file_sha256  # noqa: E402
from furling_verifiers.io import read_jsonl, utc_now, write_json, write_jsonl  # noqa: E402
from furling_verifiers.recruitment_token_covariates import (  # noqa: E402
    CLAIM_BOUNDARY,
    build_recruitment_token_covariates,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Join label-free llama-server token receipts to finalized recruitment capture IDs."
    )
    parser.add_argument("--capture-index", type=Path, required=True)
    parser.add_argument("--anchors", type=Path, required=True)
    parser.add_argument("--rollouts", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--run-id", default="recruitment_token_covariates_0001")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    rows = build_recruitment_token_covariates(
        read_jsonl(args.capture_index),
        read_jsonl(args.anchors),
        read_jsonl(args.rollouts),
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.out_dir / "token_covariates.jsonl"
    write_jsonl(output_path, rows)
    context_counts = [int(row["context_token_count"]) for row in rows]
    target_counts = [int(row["target_token_count"]) for row in rows]
    write_json(
        args.out_dir / "manifest.json",
        {
            "run_id": args.run_id,
            "status": "completed",
            "generated_at_utc": utc_now(),
            "capture_count": len(rows),
            "source_type_counts": dict(sorted(Counter(str(row["source_type"]) for row in rows).items())),
            "context_token_count_range": [min(context_counts), max(context_counts)],
            "target_token_count_range": [min(target_counts), max(target_counts)],
            "token_count_source": "llama_server_reported_usage",
            "behavioral_labels_read": False,
            "condition_key_read": False,
            "input_sha256": {
                "capture_index": file_sha256(args.capture_index),
                "anchors": file_sha256(args.anchors),
                "rollouts": file_sha256(args.rollouts),
            },
            "output_sha256": file_sha256(output_path),
            "claim_boundary": CLAIM_BOUNDARY,
            "outputs": {
                "token_covariates": str(output_path),
                "manifest": str(args.out_dir / "manifest.json"),
            },
        },
    )
    print(f"joined exact token receipts for {len(rows)} capture targets")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
