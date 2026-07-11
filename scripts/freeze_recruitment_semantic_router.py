from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from furling_verifiers.annotations import file_sha256  # noqa: E402
from furling_verifiers.io import read_jsonl, utc_now, write_json  # noqa: E402
from furling_verifiers.semantic_router import (  # noqa: E402
    build_router_examples,
    fit_semantic_router,
    validate_router_artifact,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Freeze the response-only semantic router from adjudicated 0.8B labels.")
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--joined-annotations", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--router-id", default="recruitment_semantic_router_0001")
    parser.add_argument("--seed", type=int, default=20260711)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    examples = build_router_examples(read_jsonl(args.tasks), read_jsonl(args.joined_annotations))
    artifact = fit_semantic_router(examples, seed=args.seed, router_id=args.router_id)
    artifact["generated_at_utc"] = utc_now()
    artifact["input_sha256"] = {
        "tasks": file_sha256(args.tasks),
        "joined_annotations": file_sha256(args.joined_annotations),
    }
    artifact["labels_used_for_flow_generation"] = False
    artifact["frozen_before_larger_model_generation"] = artifact["status"] == "frozen_for_scale"
    validate_router_artifact(artifact, require_frozen=False)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, artifact)
    print(
        json.dumps(
            {
                "status": artifact["status"],
                "heldout_accuracy": artifact["heldout_metrics"]["accuracy"],
                "heldout_macro_f1": artifact["heldout_metrics"]["macro_f1_observed_classes"],
                "out": str(args.out),
            },
            sort_keys=True,
        )
    )
    return 0 if artifact["status"] == "frozen_for_scale" else 2


if __name__ == "__main__":
    raise SystemExit(main())
