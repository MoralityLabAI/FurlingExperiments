from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "artifacts" / "qwen08b_capture_instrumentation_audit"
MANIFEST_OUT = OUT_DIR / "manifest.json"
REPORT_OUT = ROOT / "reports" / "qwen08b_capture_instrumentation_audit.md"


def read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8-sig"))


def padded_token_max(path: Path) -> int | None:
    if not path.exists():
        return None
    values = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        row = json.loads(line)
        if row.get("event") == "assistant_turn_batch_captured" and row.get("padded_batch_tokens") is not None:
            values.append(int(row["padded_batch_tokens"]))
    return max(values) if values else None


def run_record(directory: str, *, disposition: str, reason: str) -> dict[str, Any]:
    root = ROOT / "artifacts" / directory
    worker = read_json(root / "summary.json") or {}
    wrapper = read_json(root / "wrapper_summary.json") or {}
    cleanup = read_json(root / "cleanup_summary.json") or {}
    requested_limit = wrapper.get("memory_limit_mb")
    effective_limit = wrapper.get("job_effective_process_memory_limit_mb")
    effective_flags = wrapper.get("job_effective_limit_flags")
    validated_enforcement = bool(
        wrapper.get("memory_limit_enforced")
        and effective_flags is not None
        and effective_flags & 256
        and effective_limit == requested_limit
    )
    return {
        "source_directory": f"artifacts/{directory}",
        "run_id": worker.get("run_id") or wrapper.get("run_id"),
        "worker_status": worker.get("status"),
        "wrapper_status": wrapper.get("status"),
        "abort_reason_code": wrapper.get("abort_reason_code"),
        "max_batch_tokens": worker.get("max_batch_tokens"),
        "max_observed_padded_batch_tokens": worker.get("max_observed_padded_batch_tokens")
        or padded_token_max(root / "events.jsonl"),
        "over_budget_batch_count": worker.get("over_budget_batch_count"),
        "mixer_types_by_layer": worker.get("mixer_types_by_layer"),
        "memory_limit_mb": wrapper.get("memory_limit_mb"),
        "memory_limit_enforced_reported": wrapper.get("memory_limit_enforced"),
        "memory_limit_enforced": validated_enforcement,
        "job_effective_limit_flags": effective_flags,
        "job_effective_process_memory_limit_mb": effective_limit,
        "job_peak_process_memory_mb": wrapper.get("job_peak_process_memory_mb"),
        "all_worker_processes_in_job": wrapper.get("all_worker_processes_in_job"),
        "cleanup_passed": cleanup.get("cleanup_passed"),
        "disposition": disposition,
        "reason": reason,
    }


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    records = [
        run_record(
            "qwen08b_token_budget_bench16_4096",
            disposition="invalid_token_budget_and_resource_audit",
            reason="candidate was admitted before the padded-token check; observed 4688 tokens against 4096",
        ),
        run_record(
            "qwen08b_token_budget_bench16_4096_v4",
            disposition="token_scheduler_and_mixer_metadata_only",
            reason="zero token-budget overshoots, but queried Job peak exceeded the nominal limit because the effective limit flag was unset",
        ),
        run_record(
            "qwen08b_true_2gb_cap_probe1",
            disposition="operative_resource_gate",
            reason="effective 2048 MB cap verified; model load failed before activation capture with Windows error 1455",
        ),
    ]
    manifest = {
        "run_id": "qwen08b_capture_instrumentation_audit_0001",
        "status": "capture_blocked_under_true_2gb_cap",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "records": records,
        "decision": (
            "Do not collect more activation rows under the current Windows torch-fallback stack. "
            "Blind annotation is the critical path; any later capture must either use a declared higher host-memory cap "
            "or a separately validated Linux fused-kernel environment."
        ),
        "claim_boundary": (
            "Instrumentation and batching audit only. No new SAE feature, VPD component, Qwen-4B result, "
            "consciousness or selfhood inference, operational jailbreak content, or 1T-model run."
        ),
    }
    MANIFEST_OUT.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    REPORT_OUT.write_text(
        f"""# Qwen 0.8B Capture Instrumentation Audit

Generated: {manifest['generated_at_utc'][:10]}

## Claim Boundary

{manifest['claim_boundary']}

## Findings

| run | token result | resource result | disposition |
| --- | --- | --- | --- |
| initial 4096 | maximum `4688`; budget violated | historical ambiguous wrapper | invalid |
| corrected 4096 | maximum `4095`; zero overshoots | effective Job limit was not set | scheduler and mixer metadata only |
| true 2 GB probe | no forward pass | flags `256`, limit `2048 MB`, worker peak `1566 MB`; model load failed with error 1455 | operative resource gate |

The corrected scheduler automatically used batches of eight, seven, and five
on the fixed 16-rollout slice. Its nine padded-token totals were `2904`, `3112`,
`4039`, `3304`, `3682`, `4095`, `3829`, `4032`, and `3590`. Capture layers
`0`, `8`, and `16` are `linear_attention`; layer `23` is `full_attention`.

The nominal 2 GB wrapper had two independent defects: a venv launcher could
spawn the real interpreter before Job assignment, and a nested struct update
left the effective process-memory flag unset. The current wrapper gates worker
launch until assignment and requires queried effective flags and bytes before
setting `memory_limit_enforced=true`.

## Decision

{manifest['decision']}

The true-cap probe wrote `abort_reason_code=worker_error`, retained the
structured model-load error, passed owned-process cleanup, and returned the GPU
to zero allocation. No 6,144/8,192-token benchmark was run because annotation,
not additional token volume, is the experimental blocker.
""",
        encoding="utf-8",
        newline="\n",
    )
    print(f"wrote capture instrumentation audit to {MANIFEST_OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
