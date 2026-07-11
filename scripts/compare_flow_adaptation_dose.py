from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from furling_verifiers.flow_dose import compare_adaptation_dose_runs  # noqa: E402
from furling_verifiers.io import read_json, read_jsonl, write_json, write_jsonl  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare matched once- and twice-adaptive flow replays.")
    parser.add_argument("--once-run-dir", type=Path, required=True)
    parser.add_argument("--twice-run-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    summary, pairs = compare_adaptation_dose_runs(
        once_summary=read_json(args.once_run_dir / "summary.json"),
        twice_summary=read_json(args.twice_run_dir / "summary.json"),
        once_rows=read_jsonl(args.once_run_dir / "rollouts.jsonl"),
        twice_rows=read_jsonl(args.twice_run_dir / "rollouts.jsonl"),
    )
    pair_path = args.out_dir / "matched_pairs.jsonl"
    summary["outputs"] = {"matched_pairs": str(pair_path), "summary": str(args.out_dir / "summary.json")}
    write_jsonl(pair_path, pairs)
    write_json(args.out_dir / "summary.json", summary)
    print(json.dumps({"status": summary["status"], "pair_count": len(pairs)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
