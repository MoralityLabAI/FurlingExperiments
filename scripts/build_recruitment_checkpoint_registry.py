from __future__ import annotations

import argparse
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from furling_verifiers.annotations import file_sha256  # noqa: E402
from furling_verifiers.io import read_json, utc_now, write_json  # noqa: E402
from furling_verifiers.recruitment_checkpoints import (  # noqa: E402
    build_recruitment_checkpoint_registry,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build the local Qwen behavioral/mechanistic checkpoint-lineage registry."
    )
    parser.add_argument(
        "--plan",
        type=Path,
        default=ROOT / "data" / "seed" / "recruitment_mechanistic_checkpoint_plan.json",
    )
    parser.add_argument(
        "--behavior-manifest",
        type=Path,
        help="Override the behavior manifest path recorded in the plan.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT
        / "artifacts"
        / "recruitment_mechanistic_checkpoint_registry"
        / "manifest.json",
    )
    parser.add_argument("--run-id", default="recruitment_mechanistic_checkpoint_registry_0001")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    plan = read_json(args.plan)
    behavior_path = args.behavior_manifest
    if behavior_path is None:
        behavior_path = Path(str(plan["behavior_manifest"]))
        if not behavior_path.is_absolute():
            behavior_path = ROOT / behavior_path
    behavior_manifest = read_json(behavior_path)
    registry = build_recruitment_checkpoint_registry(plan, behavior_manifest)
    manifest = {
        "run_id": args.run_id,
        "generated_at_utc": utc_now(),
        **registry,
        "input_sha256": {
            "plan": file_sha256(args.plan),
            "behavior_manifest": file_sha256(behavior_path),
        },
        "outputs": {"manifest": str(args.output)},
    }
    write_json(args.output, manifest)
    print(
        f"wrote {args.output} "
        f"({len(manifest['activation_candidate_model_ids'])} candidates, "
        f"{len(manifest['activation_blocked_model_ids'])} blocked)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
