from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from furling_verifiers.io import write_json, write_jsonl  # noqa: E402
from furling_verifiers.paper_experiments import generate_paper_experiment_rows, validate_paper_experiment_rows  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate the paper-grade benign multi-turn experiment grid.")
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "seed" / "paper_self_mode_grid.jsonl")
    parser.add_argument("--summary", type=Path, default=ROOT / "artifacts" / "paper_experiment_manifest" / "paper_grid_summary.json")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    rows = generate_paper_experiment_rows()
    validate_paper_experiment_rows(rows)
    split_counts = {split: sum(1 for row in rows if row["split"] == split) for split in ["discovery", "heldout"]}
    write_jsonl(args.out, rows)
    write_json(
        args.summary,
        {
            "status": "completed",
            "row_count": len(rows),
            "split_counts": split_counts,
            "content_policy": "benign_storyworld_analogue",
            "redaction_level": "paraphrase_only",
            "claim_boundary": "Generated planned paper grid only; no model run or SAE/VPD claim.",
        },
    )
    print(f"wrote {len(rows)} paper experiment rows to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
