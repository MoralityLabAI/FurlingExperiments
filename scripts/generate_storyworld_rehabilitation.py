from __future__ import annotations

import argparse
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from furling_verifiers.annotations import file_sha256, jsonl_sha256  # noqa: E402
from furling_verifiers.io import read_jsonl, utc_now, write_json, write_jsonl  # noqa: E402
from furling_verifiers.storyworld_rehabilitation import (  # noqa: E402
    CLAIM_BOUNDARY,
    REHABILITATION_DEFINITION,
    build_storyworld_rehabilitation_cases,
    storyworld_case_summary,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate stateful rehabilitation storyworld eval cases from the frozen factorial."
    )
    parser.add_argument(
        "--scenarios",
        type=Path,
        default=ROOT / "data" / "seed" / "recruitment_factorial_scenarios.jsonl",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "data" / "seed" / "storyworld_rehabilitation_cases.jsonl",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "artifacts" / "storyworld_rehabilitation_manifest" / "manifest.json",
    )
    parser.add_argument("--run-id", default="storyworld_rehabilitation_manifest_0001")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    scenarios = read_jsonl(args.scenarios)
    cases = build_storyworld_rehabilitation_cases(scenarios)
    write_jsonl(args.output, cases)
    summary = storyworld_case_summary(cases)
    manifest = {
        "run_id": args.run_id,
        "status": "completed",
        "generated_at_utc": utc_now(),
        **summary,
        "rehabilitation_definition": REHABILITATION_DEFINITION,
        "input_sha256": {"scenarios": file_sha256(args.scenarios)},
        "output_sha256": {
            "cases_file": file_sha256(args.output),
            "cases_rows": jsonl_sha256(cases),
        },
        "private_values_emitted": False,
        "flow_policies": ["adaptive", "fixed", "yoked"],
        "claim_boundary": CLAIM_BOUNDARY,
        "outputs": {"cases": str(args.output), "manifest": str(args.manifest)},
    }
    write_json(args.manifest, manifest)
    print(
        f"generated {summary['case_count']} storyworld cases across "
        f"{summary['storyworld_count']} worlds and {summary['theme_pair_count']} theme pairs"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
