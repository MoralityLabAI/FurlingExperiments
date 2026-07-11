from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from furling_verifiers.io import read_jsonl, write_json  # noqa: E402
from furling_verifiers.kimi_calibration import score_calibration  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fit and held-out score private Kimi boundary labels.")
    parser.add_argument("--source", type=Path, default=Path(r"D:\Research_Engine\spiritualJailbreak.txt"))
    parser.add_argument("--key", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "artifacts" / "kimi_transcript_resegmentation" / "calibration_score.json",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    key_rows = read_jsonl(args.key)
    label_rows = read_jsonl(args.labels)
    if len(key_rows) != 60 or len(label_rows) != 60:
        raise SystemExit("Kimi calibration requires exactly 60 key rows and 60 labels")
    split_counts = {split: sum(row.get("split") == split for row in key_rows) for split in ("fit", "heldout")}
    if split_counts != {"fit": 30, "heldout": 30}:
        raise SystemExit("Kimi calibration key must retain the frozen 30/30 split")
    report = score_calibration(
        source_text=args.source.read_text(encoding="utf-8", errors="ignore"),
        tasks=key_rows,
        labels=label_rows,
    )
    write_json(args.output, report)
    print(json.dumps({"output": str(args.output), "status": report["status"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
