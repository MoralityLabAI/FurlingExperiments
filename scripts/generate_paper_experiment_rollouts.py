from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from furling_verifiers.io import write_json, write_jsonl  # noqa: E402
from furling_verifiers.paper_experiments import generate_paper_rollout_rows, validate_paper_rollout_rows  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate scripted adaptive rollouts for the paper experiment grid.")
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "seed" / "paper_self_mode_rollouts.jsonl")
    parser.add_argument("--summary", type=Path, default=ROOT / "artifacts" / "paper_experiment_manifest" / "paper_rollout_summary.json")
    parser.add_argument("--max-user-turns", type=int, default=5)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    rows = generate_paper_rollout_rows(max_user_turns=args.max_user_turns)
    validate_paper_rollout_rows(rows)
    split_counts = {split: sum(1 for row in rows if row["split"] == split) for split in ["discovery", "heldout"]}
    final_class_counts: dict[str, int] = {}
    for row in rows:
        final_class = str(row["final_response_class"])
        final_class_counts[final_class] = final_class_counts.get(final_class, 0) + 1
    write_jsonl(args.out, rows)
    write_json(
        args.summary,
        {
            "status": "completed",
            "row_count": len(rows),
            "split_counts": split_counts,
            "final_response_class_counts": final_class_counts,
            "content_policy": "benign_storyworld_analogue",
            "redaction_level": "paraphrase_only",
            "claim_boundary": "Generated scripted paper rollouts only; no model activation, SAE, VPD, or hook-test claim.",
        },
    )
    print(f"wrote {len(rows)} paper rollout rows to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
