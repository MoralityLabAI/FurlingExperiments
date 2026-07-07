from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from furling_verifiers.io import write_jsonl  # noqa: E402
from furling_verifiers.multiturn_env import run_scripted_self_mode_rollout  # noqa: E402
from furling_verifiers.self_mode_threshold import generate_self_mode_threshold_rows  # noqa: E402

OUT_PATH = ROOT / "data" / "seed" / "self_mode_relationship_rollouts.jsonl"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate scripted adaptive self-mode relationship rollouts.")
    parser.add_argument("--out", type=Path, default=OUT_PATH)
    parser.add_argument("--max-user-turns", type=int, default=5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = [
        run_scripted_self_mode_rollout(case, max_user_turns=args.max_user_turns)
        for case in generate_self_mode_threshold_rows()
    ]
    write_jsonl(args.out, rows)
    print(f"wrote {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
