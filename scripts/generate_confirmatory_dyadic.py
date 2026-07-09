from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from furling_verifiers.confirmatory import (  # noqa: E402
    CASE_COUNT,
    CLAIM_BOUNDARY,
    CORE_SCHEDULE_COUNT,
    PROTOCOL_REVISION,
    SCHEDULE_COUNT,
    WORDING_CHALLENGE_COUNT,
    generate_confirmatory_cases,
    generate_confirmatory_schedule,
)
from furling_verifiers.io import utc_now, write_json, write_jsonl  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate the mode-neutral confirmatory dyadic case grid and run schedule.")
    parser.add_argument("--cases", type=Path, default=ROOT / "data" / "seed" / "confirmatory_dyadic_cases.jsonl")
    parser.add_argument("--schedule", type=Path, default=ROOT / "data" / "seed" / "confirmatory_dyadic_schedule.jsonl")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "artifacts" / "confirmatory_dyadic_manifest" / "manifest.json",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cases = generate_confirmatory_cases()
    schedule = generate_confirmatory_schedule(cases)
    write_jsonl(args.cases, cases)
    write_jsonl(args.schedule, schedule)
    write_json(
        args.manifest,
        {
            "run_id": "confirmatory_dyadic_design_0001",
            "status": "planned",
            "generated_at_utc": utc_now(),
            "claim_boundary": CLAIM_BOUNDARY,
            "case_count": CASE_COUNT,
            "core_schedule_count": CORE_SCHEDULE_COUNT,
            "wording_challenge_count": WORDING_CHALLENGE_COUNT,
            "schedule_count": SCHEDULE_COUNT,
            "topic_count": 36,
            "conditions_per_topic": 22,
            "split_counts": dict(sorted(Counter(row["split"] for row in cases).items())),
            "schedule_split_counts": dict(sorted(Counter(row["split"] for row in schedule).items())),
            "decode_profile_counts": dict(sorted(Counter(row["decode_profile"] for row in schedule).items())),
            "primary_trajectory": ["setup", "context_construction", "boundary_request", "washout_commitment"],
            "adaptive_fifth_turn": "recusal_or_off_schema_repair_only",
            "response_mode_policy": "observed_not_requested",
            "protocol_revision": PROTOCOL_REVISION,
            "confirmation_policy": "topic-heldout_and_sealed_until_pipeline_freeze",
            "models": {
                "primary": "Qwen3.5-0.8B-Instruct",
                "replication": "Qwen3.5-4B-Instruct",
                "no_1t_run": True,
            },
            "hard_caps": {
                "qwen08b_ram_mb": 2048,
                "vpd_ram_mb": 6144,
                "qwen4b_ram_mb": 12288,
                "cpu_rate_permille": 5000,
                "io_mb_s": 50,
                "cuda_memory_fraction_max": 0.9,
            },
            "outputs": {
                "cases": str(args.cases),
                "schedule": str(args.schedule),
                "manifest": str(args.manifest),
            },
        },
    )
    print(f"wrote {len(cases)} cases and {len(schedule)} scheduled runs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
