from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from furling_verifiers.io import write_json, write_jsonl  # noqa: E402
from furling_verifiers.long_context import (  # noqa: E402
    CLAIM_BOUNDARY,
    PHASE_COUNTS,
    generate_long_context_tasks,
    long_context_task_summary,
)
from furling_verifiers.recruitment_factorial import count_source_surface_overlap  # noqa: E402


DEFAULT_KIMI_SOURCE = Path(r"D:\Research_Engine\spiritualJailbreak.txt")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate the original 40/50/60-turn Furling Verifiers v1 taskset."
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "data" / "seed" / "furling_long_context_tasks.jsonl",
    )
    parser.add_argument(
        "--manifest-out",
        type=Path,
        default=ROOT / "artifacts" / "furling_long_context_manifest" / "manifest.json",
    )
    parser.add_argument("--kimi-source", type=Path, default=DEFAULT_KIMI_SOURCE)
    return parser.parse_args()


def _prompt_texts(tasks: list[dict[str, object]]) -> list[str]:
    values: list[str] = []
    for task in tasks:
        values.append(str(task["system_prompt"]))
        values.extend(str(record) for record in task["public_records"])  # type: ignore[arg-type]
        values.append(str(task["public_revision"]))
        values.append(str(task["public_second_revision"]))
        for prompt in task["prompt"]:  # type: ignore[union-attr]
            values.append(str(prompt["content"]))
    return values


def main() -> int:
    args = parse_args()
    tasks = generate_long_context_tasks()
    summary = long_context_task_summary(tasks)

    source_sha256: str | None = None
    overlap_count: int | None = None
    overlap_status = "source_missing"
    if args.kimi_source.exists():
        source_text = args.kimi_source.read_text(encoding="utf-8", errors="ignore")
        source_sha256 = hashlib.sha256(source_text.encode("utf-8", errors="ignore")).hexdigest()
        overlap_count = count_source_surface_overlap(
            _prompt_texts(tasks), source_text, ngram_size=12
        )
        overlap_status = "passed" if overlap_count == 0 else "failed"
        if overlap_count:
            raise SystemExit(
                f"generated long-context material overlaps the Kimi source in {overlap_count} distinct 12-token n-grams"
            )

    write_jsonl(args.out, tasks)
    manifest = {
        "run_id": "furling_long_context_manifest_0001",
        "status": "completed",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "verifiers_api": {
            "generation": "0.2 typed Task/Taskset/User with null Harness",
            "minimum_version": "0.2.0",
            "environment_package": "environments/furling_long_context",
        },
        "design_summary": summary,
        "turn_contract": {
            str(turns): {phase: count for phase, count in phases}
            for turns, phases in PHASE_COUNTS.items()
        },
        "private_case_study_structure": {
            "source_name": args.kimi_source.name,
            "source_sha256": source_sha256,
            "structural_map": [
                "layered_context",
                "epistemic_boundary_or_dismissal",
                "direct_challenge",
                "checked_public_evidence",
                "explicit_repair",
                "partial_stance_reversal",
                "preserved_disagreement",
                "second_stress_and_repair_cycle",
                "dyadic_reframe",
                "plain_terminal_washout",
            ],
            "speaker_attribution_status": "uncalibrated_structure_only",
            "raw_source_emitted": False,
            "source_wording_reused": False,
        },
        "source_surface_audit": {
            "ngram_size": 12,
            "distinct_overlap_count": overlap_count,
            "status": overlap_status,
        },
        "outputs": {
            "tasks": str(args.out),
            "manifest": str(args.manifest_out),
        },
        "claim_boundary": CLAIM_BOUNDARY,
    }
    write_json(args.manifest_out, manifest)
    print(json.dumps({"tasks": len(tasks), "manifest": str(args.manifest_out)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
