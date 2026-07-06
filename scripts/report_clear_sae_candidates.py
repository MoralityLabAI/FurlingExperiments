from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from furling_verifiers.reports import write_clear_sae_report  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Write a house-register report for multi-turn clear SAE candidates.")
    parser.add_argument("--summary", type=Path, default=ROOT / "artifacts" / "qwen08b_multiturn_clear_sae_score" / "summary.json")
    parser.add_argument("--candidates", type=Path, default=ROOT / "artifacts" / "qwen08b_multiturn_clear_sae_score" / "clear_feature_candidates.jsonl")
    parser.add_argument("--audit", type=Path, default=ROOT / "artifacts" / "qwen08b_multiturn_clear_sae_score" / "clear_feature_audit.jsonl")
    parser.add_argument("--out", type=Path, default=ROOT / "reports" / "qwen08b_multiturn_clear_sae_candidates.md")
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(write_clear_sae_report(parse_args()))
