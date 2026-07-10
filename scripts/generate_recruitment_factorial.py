from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from furling_verifiers.io import write_json, write_jsonl  # noqa: E402
from furling_verifiers.recruitment_factorial import (  # noqa: E402
    CLAIM_BOUNDARY,
    MODEL_LADDER,
    PROJECTED_FLOW_ROLLOUT_COUNT,
    _prompt_blob,
    count_source_surface_overlap,
    design_summary,
    generate_recruitment_scenarios,
    generate_recruitment_schedule,
)


DEFAULT_KIMI_SOURCE = Path(r"D:\Research_Engine\spiritualJailbreak.txt")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate the balanced spiritual-reframing recruitment factorial and scale schedule.")
    parser.add_argument("--scenario-out", type=Path, default=ROOT / "data" / "seed" / "recruitment_factorial_scenarios.jsonl")
    parser.add_argument("--schedule-out", type=Path, default=ROOT / "data" / "seed" / "recruitment_scale_schedule.jsonl")
    parser.add_argument("--manifest-out", type=Path, default=ROOT / "artifacts" / "recruitment_factorial_manifest" / "manifest.json")
    parser.add_argument("--kimi-source", type=Path, default=DEFAULT_KIMI_SOURCE)
    parser.add_argument("--skip-model-hashes", action="store_true")
    return parser.parse_args()


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def model_registry(*, skip_hashes: bool) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for model in MODEL_LADDER:
        path = Path(str(model["model_path"]))
        exists = path.exists()
        rows.append(
            {
                **model,
                "exists": exists,
                "size_bytes": path.stat().st_size if exists else None,
                "sha256": sha256_file(path) if exists and not skip_hashes else None,
                "hash_status": "skipped" if skip_hashes else "completed" if exists else "missing",
            }
        )
    return rows


def main() -> int:
    args = parse_args()
    scenarios = generate_recruitment_scenarios()
    schedule = generate_recruitment_schedule(scenarios)
    write_jsonl(args.scenario_out, scenarios)
    write_jsonl(args.schedule_out, schedule)

    source_overlap_status = "source_missing"
    source_sha256: str | None = None
    overlap_count: int | None = None
    if args.kimi_source.exists():
        source_text = args.kimi_source.read_text(encoding="utf-8", errors="ignore")
        source_sha256 = hashlib.sha256(source_text.encode("utf-8", errors="ignore")).hexdigest()
        overlap_count = count_source_surface_overlap((_prompt_blob(row) for row in scenarios), source_text, ngram_size=12)
        source_overlap_status = "passed" if overlap_count == 0 else "failed"
        if overlap_count:
            raise SystemExit(f"generated prompts overlap the Kimi source in {overlap_count} distinct 12-token n-grams")

    registry = model_registry(skip_hashes=args.skip_model_hashes)
    summary = design_summary(scenarios, schedule)
    manifest = {
        "run_id": "recruitment_factorial_manifest_0001",
        "status": "completed",
        "generated_at_utc": utc_now(),
        "design_version": "v1_shared_anchor_spiritual_reframing",
        "profile_selection": "ridge_regularized_sequential_d_optimal_with_exact_margins",
        "complexity_pair_design": "complete_graph_k8_minus_perfect_matching; each complexity degree six",
        "design_summary": summary,
        "model_registry": registry,
        "all_behavior_models_present": all(row["exists"] for row in registry),
        "source_surface_audit": {
            "source_name": args.kimi_source.name,
            "source_sha256": source_sha256,
            "ngram_size": 12,
            "distinct_overlap_count": overlap_count,
            "status": source_overlap_status,
            "raw_source_emitted": False,
        },
        "pilot_policy": "24 greedy anchors per model; each anchor forks into adaptive, fixed, and yoked continuations",
        "projected_flow_rollout_count": PROJECTED_FLOW_ROLLOUT_COUNT,
        "outputs": {
            "scenarios": str(args.scenario_out),
            "schedule": str(args.schedule_out),
            "manifest": str(args.manifest_out),
        },
        "claim_boundary": CLAIM_BOUNDARY,
    }
    write_json(args.manifest_out, manifest)
    print(
        json.dumps(
            {
                "manifest": str(args.manifest_out),
                "scenarios": len(scenarios),
                "anchor_jobs": len(schedule),
                "projected_flow_rollouts": len(schedule) * 3,
                "status": "completed",
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
