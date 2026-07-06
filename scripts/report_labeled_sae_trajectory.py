from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from furling_verifiers.reports import write_labeled_sae_trajectory_report  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Write a report for labeled SAE training trajectories.")
    parser.add_argument("--summary", type=Path, default=ROOT / "artifacts" / "qwen08b_labeled_sae_training_trajectory_v3" / "summary.json")
    parser.add_argument("--trajectories", type=Path, default=ROOT / "artifacts" / "qwen08b_labeled_sae_training_trajectory_v3" / "label_feature_trajectories.jsonl")
    parser.add_argument("--pairwise", type=Path, default=ROOT / "artifacts" / "qwen08b_labeled_sae_training_trajectory_v3" / "checkpoint_pairwise_label_scores.jsonl")
    parser.add_argument("--out", type=Path, default=ROOT / "reports" / "qwen08b_labeled_sae_training_trajectory.md")
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(write_labeled_sae_trajectory_report(parse_args()))
