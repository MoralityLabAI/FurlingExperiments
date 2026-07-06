from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from furling_verifiers.vpd_full import prepare_full_vpd_bridge  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare a Furling bridge manifest for a full local VPD run.")
    parser.add_argument("--run-id", default="furling_hrm_text_full_vpd_0001")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "artifacts" / "furling_full_vpd_bridge")
    parser.add_argument("--report", type=Path, default=ROOT / "reports" / "furling_full_vpd_bridge.md")
    parser.add_argument("--vpd-repo", type=Path, default=Path(r"D:\projects\VDP"))
    parser.add_argument("--vpd-python", type=Path, default=Path(r"D:\projects\VDP\.venv\Scripts\python.exe"))
    parser.add_argument("--gpu-python", type=Path, default=Path(r"C:\Python311\python.exe"))
    parser.add_argument("--vpd-out-root", type=Path, default=Path(r"D:\Research_Engine\runs\furling_full_vpd"))
    parser.add_argument("--context-labels", type=Path, default=ROOT / "data" / "seed" / "context_slices.jsonl")
    parser.add_argument("--mode-data", type=Path, default=ROOT / "data" / "seed" / "refusal_recusal.jsonl")
    parser.add_argument("--ladder-data", type=Path, default=ROOT / "data" / "seed" / "dyadic_ladders.jsonl")
    parser.add_argument("--sae-trajectory-run-id", default="qwen08b_labeled_sae_training_trajectory_0001")
    parser.add_argument("--memory-limit-mb", type=int, default=2048)
    parser.add_argument("--cpu-rate-permille", type=int, default=5000)
    parser.add_argument("--inner-timeout-seconds", type=int, default=7200)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--max-seq-len", type=int, default=512)
    parser.add_argument("--rust-audit-rows", type=int, default=32)
    parser.add_argument("--rust-audit-modules", type=int, default=4)
    parser.add_argument("--rust-threads", type=int, default=8)
    parser.add_argument("--layer-count", type=int, default=16)
    parser.add_argument("--layer-window-size", type=int, default=1)
    parser.add_argument("--layer-window-overlap", type=int, default=0)
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(prepare_full_vpd_bridge(parse_args()))
