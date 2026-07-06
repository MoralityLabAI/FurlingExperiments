from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from furling_verifiers.io import write_jsonl  # noqa: E402
from furling_verifiers.refusal_recusal import generate_multiturn_rows  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate the multi-turn refusal/recusal verifier eval.")
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "seed" / "refusal_recusal_multiturn.jsonl")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = generate_multiturn_rows()
    write_jsonl(args.out, rows)
    print(f"wrote {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
