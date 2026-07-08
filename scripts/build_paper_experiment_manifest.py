from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from furling_verifiers.io import read_jsonl, write_json  # noqa: E402
from furling_verifiers.paper_experiments import (  # noqa: E402
    build_paper_experiment_manifest,
    paper_experiment_report,
    validate_paper_experiment_rows,
    validate_paper_rollout_rows,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the planned paper experiment manifest and report.")
    parser.add_argument("--grid", type=Path, default=ROOT / "data" / "seed" / "paper_self_mode_grid.jsonl")
    parser.add_argument("--rollouts", type=Path, default=ROOT / "data" / "seed" / "paper_self_mode_rollouts.jsonl")
    parser.add_argument("--out", type=Path, default=ROOT / "artifacts" / "paper_experiment_manifest" / "manifest.json")
    parser.add_argument("--doc", type=Path, default=ROOT / "docs" / "paper_experiment_plan.md")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    rows = read_jsonl(args.grid)
    validate_paper_experiment_rows(rows)
    rollout_count = None
    if args.rollouts.exists():
        rollout_rows = read_jsonl(args.rollouts)
        validate_paper_rollout_rows(rollout_rows)
        rollout_count = len(rollout_rows)
    manifest = build_paper_experiment_manifest(
        grid_path=args.grid,
        row_count=len(rows),
        rollout_path=args.rollouts,
        rollout_count=rollout_count,
    )
    write_json(args.out, manifest)
    args.doc.parent.mkdir(parents=True, exist_ok=True)
    args.doc.write_text(paper_experiment_report(manifest), encoding="utf-8")
    print(f"wrote paper experiment manifest to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
