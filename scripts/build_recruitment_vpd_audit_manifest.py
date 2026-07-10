from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from furling_verifiers.io import read_jsonl, write_json  # noqa: E402
from furling_verifiers.recruitment_vpd import (  # noqa: E402
    build_recruitment_vpd_manifest,
    inspect_rust_backend,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a fail-closed recruitment SAE-to-VPD audit manifest.")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--component-selections", type=Path)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--model-sha256", required=True)
    parser.add_argument(
        "--vpd-worktree", type=Path,
        default=Path(r"D:\Research_Engine\worktrees\VPD-furling-audit"),
    )
    parser.add_argument(
        "--rust-python", type=Path,
        default=Path(r"D:\Research_Engine\venvs\vpd-furling-rust\Scripts\python.exe"),
    )
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    candidates = read_jsonl(args.candidates)
    selections = read_jsonl(args.component_selections) if args.component_selections else None
    backend = inspect_rust_backend(vpd_worktree=args.vpd_worktree, rust_python=args.rust_python)
    manifest = build_recruitment_vpd_manifest(
        run_id=args.run_id,
        candidates=candidates,
        candidate_source=args.candidates,
        model_id=args.model_id,
        model_sha256=args.model_sha256.lower(),
        backend=backend,
        selections=selections,
    )
    write_json(args.output, manifest)
    print(f"wrote {args.output} ({manifest['status']}, {len(manifest['jobs'])} jobs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
