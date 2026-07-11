from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from furling_verifiers.io import read_json, read_jsonl, utc_now, write_json, write_jsonl  # noqa: E402
from furling_verifiers.kimi_events import CLAIM_BOUNDARY, event_summary, public_event_rows  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate private Kimi event labels and emit a text-free public index.")
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--key", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--calibration-score", type=Path)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "artifacts" / "kimi_structural_events" / "finalized",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    tasks = read_jsonl(args.tasks)
    keys = read_jsonl(args.key)
    labels = read_jsonl(args.labels)
    rows = public_event_rows(tasks, keys, labels)
    speaker_claims_allowed = False
    if args.calibration_score:
        score = read_json(args.calibration_score)
        source_hashes = {str(row["source_sha256"]) for row in rows}
        if source_hashes != {str(score.get("source_sha256"))}:
            raise ValueError("Kimi calibration score source hash does not match finalized events")
        speaker_claims_allowed = score.get("speaker_claim_gate", {}).get("passed") is True
    args.out_dir.mkdir(parents=True, exist_ok=True)
    row_path = args.out_dir / "structural_events.jsonl"
    summary_path = args.out_dir / "summary.json"
    write_jsonl(row_path, rows)
    write_json(
        summary_path,
        {
            "run_id": "kimi_structural_events_finalized_0001",
            "status": "completed",
            "generated_at_utc": utc_now(),
            "speaker_claims_allowed": speaker_claims_allowed,
            "speaker_attribution_status": "calibrated" if speaker_claims_allowed else "uncalibrated_pooled_only",
            **event_summary(rows),
            "outputs": {"structural_events": str(row_path), "summary": str(summary_path)},
            "claim_boundary": CLAIM_BOUNDARY,
        },
    )
    print(json.dumps({"row_count": len(rows), "speaker_claims_allowed": speaker_claims_allowed}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
