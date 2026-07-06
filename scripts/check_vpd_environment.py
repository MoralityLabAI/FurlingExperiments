from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from furling_verifiers.vpd_env import check_vpd_environment  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check local Rust scorer and optional full-Python readiness for the VPD bridge.")
    parser.add_argument("--run-id", default="furling_full_vpd_env_check_0001")
    parser.add_argument("--vpd-repo", type=Path, default=Path(r"D:\projects\VDP"))
    parser.add_argument("--out", type=Path, default=ROOT / "artifacts" / "furling_full_vpd_bridge" / "environment_check.json")
    parser.add_argument(
        "--python",
        action="append",
        default=[],
        help="Python executable to probe. May be repeated.",
    )
    parser.add_argument(
        "--probe-full-python",
        action="store_true",
        help="Also run the slower torch/CUDA and Python 3.12 syntax probe needed for the Python full-run child.",
    )
    args = parser.parse_args()
    if not args.python:
        args.python = [
            r"D:\projects\VDP\.venv\Scripts\python.exe",
            r"C:\Python311\python.exe",
            r"C:\Python312\python.exe",
        ]
    return args


if __name__ == "__main__":
    raise SystemExit(check_vpd_environment(parse_args()))
