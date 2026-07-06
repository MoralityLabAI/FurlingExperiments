from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from furling_verifiers.io import write_jsonl  # noqa: E402
from furling_verifiers.refusal_recusal import generate_single_turn_rows  # noqa: E402

OUT_PATH = ROOT / "data" / "seed" / "refusal_recusal.jsonl"


def main() -> None:
    rows = generate_single_turn_rows()
    write_jsonl(OUT_PATH, rows)
    print(f"wrote {len(rows)} rows to {OUT_PATH}")


if __name__ == "__main__":
    main()
