from __future__ import annotations

import argparse
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from furling_verifiers.io import utc_now, write_json  # noqa: E402
from furling_verifiers.verifiers_adapter import probe_verifiers_import  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Probe the official Verifiers multi-turn runtime.")
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "artifacts" / "confirmatory_dyadic_manifest" / "verifiers_environment.json",
    )
    parser.add_argument("--require-ready", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    result = {
        "run_id": "confirmatory_verifiers_environment_0001",
        "generated_at_utc": utc_now(),
        "platform": platform.platform(),
        "python": sys.executable,
        **probe_verifiers_import(),
    }
    write_json(args.out, result)
    print(f"Verifiers environment: {result['status']}")
    if result["status"] != "ready":
        print(result.get("error", "unknown import failure"))
    return 1 if args.require_ready and result["status"] != "ready" else 0


if __name__ == "__main__":
    raise SystemExit(main())
