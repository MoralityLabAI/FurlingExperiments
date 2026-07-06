from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from furling_verifiers.vpd_full import summarize_full_vpd_bridge  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize a Furling full-VPD bridge run.")
    parser.add_argument("--manifest", type=Path, default=ROOT / "artifacts" / "furling_full_vpd_bridge" / "vpd_run_manifest.json")
    parser.add_argument("--wrapper-summary", type=Path, default=ROOT / "artifacts" / "furling_full_vpd_bridge_run" / "wrapper_summary.json")
    parser.add_argument("--vpd-summary", type=Path, default=Path(r"D:\Research_Engine\runs\furling_full_vpd\decompositions\furling_hrm_text_full_vpd_0001\runner_summary.json"))
    parser.add_argument("--out", type=Path, default=ROOT / "artifacts" / "furling_full_vpd_bridge" / "execution_summary.json")
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(summarize_full_vpd_bridge(parse_args()))
