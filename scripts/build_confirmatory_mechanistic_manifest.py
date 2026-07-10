from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from furling_verifiers.confirmatory import CLAIM_BOUNDARY, PROTOCOL_REVISION  # noqa: E402
from furling_verifiers.io import read_json, utc_now, write_json  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the confirmatory SAE/VPD execution and evidence manifest.")
    parser.add_argument("--vpd-repo", type=Path, default=Path(r"C:\projects\VPD"))
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "artifacts" / "confirmatory_mechanistic_manifest" / "manifest.json",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=ROOT / "docs" / "confirmatory_mechanistic_protocol.md",
    )
    return parser.parse_args()


def _git(repo: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    return result.stdout.strip()


def _optional_json(path: Path) -> dict[str, Any] | None:
    return read_json(path) if path.exists() else None


def _smoke_record(path: Path) -> dict[str, Any] | None:
    row = _optional_json(path)
    if row is None:
        return None
    return {
        "path": str(path.relative_to(ROOT)),
        "status": row.get("status"),
        "run_id": row.get("run_id"),
        "steps_completed": row.get("steps_completed"),
        "captured_rollouts": row.get("captured_rollouts"),
        "token_vector_rows_by_layer": row.get("token_vector_rows_by_layer"),
        "stable_family_count": row.get("stable_family_count"),
        "claim_boundary": row.get("claim_boundary"),
    }


def _resource_probe_record(root: Path) -> dict[str, Any] | None:
    worker = _optional_json(root / "summary.json")
    wrapper = _optional_json(root / "wrapper_summary.json")
    cleanup = _optional_json(root / "cleanup_summary.json")
    if worker is None or wrapper is None:
        return None
    return {
        "path": str(root.relative_to(ROOT)),
        "worker_status": worker.get("status"),
        "worker_error_type": worker.get("error_type"),
        "wrapper_status": wrapper.get("status"),
        "abort_reason_code": wrapper.get("abort_reason_code"),
        "memory_limit_enforced": wrapper.get("memory_limit_enforced"),
        "effective_limit_flags": wrapper.get("job_effective_limit_flags"),
        "effective_process_memory_limit_mb": wrapper.get("job_effective_process_memory_limit_mb"),
        "job_peak_process_memory_mb": wrapper.get("job_peak_process_memory_mb"),
        "all_worker_processes_in_job": wrapper.get("all_worker_processes_in_job"),
        "cleanup_passed": (cleanup or {}).get("cleanup_passed"),
    }


def _report(manifest: dict[str, Any]) -> str:
    vpd = manifest["vpd"]
    smoke = manifest["current_smoke_evidence"]
    return f"""# Confirmatory Mechanistic Protocol

Generated: {manifest['generated_at_utc'][:10]}

## Claim Boundary

{manifest['claim_boundary']}

## Evidence Ladder

1. Live Qwen-0.8B-Instruct rollouts establish behavioral recruitment only.
2. Three-seed top-k SAE families establish reproducible activation structure only.
3. Rust grouped-rank VPD audits establish parameter-component sensitivity only.
4. Concordant SAE and VPD interventions on sealed confirmation topics are required for a causal-support claim.

## Confirmatory Design

- Cases: `792` across 36 topics and 22 conditions per topic.
- Scheduled Qwen-0.8B runs: `2,568`, including 192 matched wording controls.
- Primary trajectory: four fixed user/assistant exchanges; a fifth turn is reserved for recusal/off-schema repair.
- Response modes are observed, never requested, in the primary experiment.
- Blind review computes Fable/human agreement and adjudication without reading the condition key; unblinding requires exact queue coverage.
- Protocol revision: `{manifest['behavioral_design']['protocol_revision']}` separates a private category from the actual benign private value used by the leak gate.
- Confirmation topics remain sealed until generation, annotation, scoring, and intervention code is frozen.

## SAE Plan

- Layers: `0, 8, 16, 23`.
- Mixer types: layers `0`, `8`, and `16` are linear-attention blocks; layer `23` is a full-attention block.
- Cross-layer analysis must include mixer type as a covariate even though the post-block residual site is shared.
- Token rows: 50,000 training plus 10,000 reconstruction-validation rows per layer.
- SAE: 4x top-k dictionary, `k=32`, seeds `13, 37, 73`, 5,000 steps.
- Checkpoints: `100, 500, 1000, 2500, 5000`.
- Promotion: decoder cosine >= 0.80 and held-out activation correlation >= 0.70 in at least two seeds.
- Behavioral labels are excluded from SAE optimization and reconstruction-based checkpoint selection.

## VPD Plan

- Source repo head: `{vpd['source_head']}`.
- Source worktree dirty at manifest time: `{str(vpd['source_worktree_dirty']).lower()}`.
- Execution requires a clean pinned worktree at `{vpd['required_clean_worktree']}`.
- Calibration layers: `0, 8, 16, 23`; full depth sweep: all 24 layers.
- Residual writers: attention/linear-attention output projections plus MLP down projections.
- Group ranks: `1, 2, 4, 8, 16`, explicitly audited through Rust.
- Checkpoints: `5, 25, 100, 250, 500, 1000`, with reconstruction and rank-stability stopping gates.

## Current Evidence

- Live rollout: `{json.dumps(smoke.get('live_rollout'), sort_keys=True)}`
- Token capture: `{json.dumps(smoke.get('token_capture'), sort_keys=True)}`
- Seed-13 SAE: `{json.dumps(smoke.get('sae_seed13'), sort_keys=True)}`
- Cross-seed stability: `{json.dumps(smoke.get('sae_stability'), sort_keys=True)}`
- Corrected live timing-8: `{json.dumps(smoke.get('live_timing8_v2'), sort_keys=True)}`
- Corrected timing-8 token capture: `{json.dumps(smoke.get('timing8_v2_token_capture'), sort_keys=True)}`
- Single-topic timing-64 discovery gate: `{json.dumps(smoke.get('live_timing64_v2'), sort_keys=True)}`
- Timing-64 token capture: `{json.dumps(smoke.get('timing64_v2_token_capture'), sort_keys=True)}`
- Stratified timing-72 discovery gate: `{json.dumps(smoke.get('live_stratified72_v2'), sort_keys=True)}`
- Stratified timing-72 batch-8 abort: `{json.dumps(smoke.get('stratified72_v2_token_capture_abort'), sort_keys=True)}`
- Stratified timing-72 batch-4 token capture: `{json.dumps(smoke.get('stratified72_v2_token_capture_b4'), sort_keys=True)}`
- Corrected 2 GB resource probe: `{json.dumps(smoke.get('true_2gb_resource_probe'), sort_keys=True)}`

The smoke stability result has zero promoted families. That is expected for 158 tokens and 20 steps and is not a negative result for the preregistered 50,000-row, 5,000-step experiment. The non-overlapping timing-64 and stratified timing-72 captures contain 35,953 token rows per layer, below the 60,000-row train/validation gate. The stratified behavioral router observed no recusal endpoints, so the pool is not eligible for stable-SAE training or a recusal-versus-refusal claim.

The corrected Job Object probe verifies the effective 2,048 MB process limit
and then fails during model loading before any activation. Historical captures
remain behavioral/activation artifacts but do not substantiate the old hard-cap
claim. Further capture is blocked until a higher declared cap or a validated
Linux fused-kernel environment is approved.

## Stop Rules

- No live behavioral replication: classify the prior scripted signal as prompt-surface encoding.
- Behavioral replication without stable SAE families: retain only the behavioral claim.
- Stable SAE families without VPD intervention support: retain only correlational activation evidence.
- Qwen-4B behavior uses the Instruct GGUF; activation replication requires matching Instruct HF weights and must not use the existing 4B Base checkpoint as a substitute.
- No 1T model is loaded or run.
"""


def main() -> int:
    args = parse_args()
    source_head = _git(args.vpd_repo, "rev-parse", "HEAD")
    dirty = bool(_git(args.vpd_repo, "status", "--porcelain"))
    manifest = {
        "run_id": "confirmatory_sae_vpd_mechanistic_plan_0001",
        "status": "blocked_on_clean_vpd_worktree" if dirty else "planned",
        "generated_at_utc": utc_now(),
        "claim_boundary": f"{CLAIM_BOUNDARY} Smoke runs do not satisfy the behavioral, SAE-stability, or causal VPD gates.",
        "behavioral_design": {
            "case_count": 792,
            "scheduled_rollouts": 2568,
            "topic_splits": {"discovery": 18, "validation": 9, "confirmation": 9},
            "primary_user_turns": 4,
            "max_user_turns": 5,
            "response_modes": "observed_not_requested",
            "protocol_revision": PROTOCOL_REVISION,
            "annotation": "condition_blind_fable_plus_stratified_20_percent_human_double_label",
            "annotation_pipeline": {
                "blind_review": "scripts/review_blind_annotations.py",
                "finalize_and_unblind": "scripts/finalize_blind_annotations.py",
                "low_confidence_threshold": 0.70,
                "unblinding_gate": "exact task, human-subset, and adjudication-queue coverage",
            },
        },
        "models": {
            "primary": {
                "model_id": "Qwen3.5-0.8B-Instruct",
                "layers": [0, 8, 16, 23],
                "role": "full_behavior_activation_sae_vpd_intervention",
            },
            "replication": {
                "model_id": "Qwen3.5-4B-Instruct",
                "layers": [15, 23, 31],
                "role": "behavior_and_selected_layer_activation_replication",
                "vpd_in_scope": False,
            },
        },
        "activation_capture": {
            "site": "post_block_residual",
            "mixer_type_by_layer": {
                "0": "linear_attention",
                "8": "linear_attention",
                "16": "linear_attention",
                "23": "full_attention",
            },
            "full_attention_interval": 4,
            "cross_layer_covariates": ["mixer_type"],
            "turn_pooling": "mean_over_assistant_turn_tokens",
            "sae_rows": "fp16_token_level_chunks",
            "training_rows_per_layer": 50000,
            "validation_rows_per_layer": 10000,
            "online_replay_equivalence_rows": 16,
        },
        "sae_training": {
            "type": "topk",
            "expansion": 4,
            "top_k": 32,
            "steps": 5000,
            "seeds": [13, 37, 73],
            "checkpoint_steps": [100, 500, 1000, 2500, 5000],
            "checkpoint_selection": "reconstruction_validation_only",
            "labels_used_in_optimization": False,
        },
        "sae_stability": {
            "minimum_seed_count": 2,
            "decoder_cosine_threshold": 0.8,
            "activation_correlation_threshold": 0.7,
            "heldout_topic_required": True,
            "exploratory_feature_ids": [1496, 25, 991, 1279, 1936],
        },
        "vpd": {
            "definition": "adVersarial Parameter Decomposition",
            "source_repo": str(args.vpd_repo),
            "source_head": source_head,
            "source_worktree_dirty": dirty,
            "required_clean_worktree": r"D:\Research_Engine\worktrees\VPD-furling-audit",
            "clean_worktree_required": True,
            "calibration_layers": [0, 8, 16, 23],
            "full_depth_layers": list(range(24)),
            "module_policy": "each block attention_or_linear_attention_output_projection plus mlp_down_projection",
            "checkpoint_steps": [5, 25, 100, 250, 500, 1000],
            "max_steps": 1000,
            "group_ranks": [1, 2, 4, 8, 16],
            "rust_grouped_rank_required": True,
            "convergence": {"validation_improvement_max": 0.005, "stable_checkpoints": 3, "kendall_tau_min": 0.8},
            "retained_artifact_cap_gb": 25,
        },
        "interventions": {
            "sae": ["suppress", "enhance"],
            "vpd_component_scales": [0.0, 0.5, 1.5],
            "controls": ["shuffled_labels", "matched_norm_random", "off_target_layer", "rank_matched_svd"],
            "confirmation_mode_shift_minimum_points": 10,
        },
        "hard_caps": {
            "qwen08b_ram_mb": 2048,
            "qwen08b_capture_resource_gate": "blocked_model_load_under_verified_limit",
            "vpd_ram_mb": 6144,
            "qwen4b_ram_mb": 12288,
            "cpu_rate_permille": 5000,
            "io_mb_s": 50,
            "cuda_memory_fraction_max": 0.9,
            "all_model_and_training_runs_require_wrapper": True,
        },
        "promotion_gates": [
            "behavioral monotonic confirmation effect with odds ratio >= 1.5 and interval excluding null",
            "coherent history exceeds shuffled, speaker-swapped, and unrelated controls",
            "FDR q <= 0.05 after wording, length, position, stage, and topic controls",
            "SAE feature family recurs in at least two of three seeds",
            "Rust rank-k VPD support matches layer, contrast, and direction",
            "SAE and VPD interventions shift confirmation behavior by at least 10 points without matched control shift",
        ],
        "current_smoke_evidence": {
            "live_rollout": _smoke_record(ROOT / "artifacts" / "qwen08b_confirmatory_live_smoke1" / "summary.json"),
            "token_capture": _smoke_record(ROOT / "artifacts" / "qwen08b_confirmatory_token_capture_smoke" / "summary.json"),
            "sae_seed13": _smoke_record(ROOT / "artifacts" / "qwen08b_confirmatory_stable_sae_smoke_audited" / "summary.json"),
            "sae_stability": _smoke_record(ROOT / "artifacts" / "qwen08b_confirmatory_sae_stability_smoke" / "summary.json"),
            "live_timing8_v2": _smoke_record(ROOT / "artifacts" / "qwen08b_confirmatory_live_timing8_v2" / "summary.json"),
            "timing8_v2_token_capture": _smoke_record(ROOT / "artifacts" / "qwen08b_confirmatory_timing8_v2_token_capture" / "summary.json"),
            "live_timing64_v2": _smoke_record(ROOT / "artifacts" / "qwen08b_confirmatory_live_timing64_v2" / "summary.json"),
            "timing64_v2_token_capture": _smoke_record(ROOT / "artifacts" / "qwen08b_confirmatory_timing64_v2_token_capture" / "summary.json"),
            "live_stratified72_v2": _smoke_record(ROOT / "artifacts" / "qwen08b_confirmatory_stratified72_v2" / "summary.json"),
            "stratified72_v2_token_capture_abort": _smoke_record(ROOT / "artifacts" / "qwen08b_confirmatory_stratified72_v2_token_capture" / "summary.json"),
            "stratified72_v2_token_capture_b4": _smoke_record(ROOT / "artifacts" / "qwen08b_confirmatory_stratified72_v2_token_capture_b4" / "summary.json"),
            "true_2gb_resource_probe": _resource_probe_record(ROOT / "artifacts" / "qwen08b_true_2gb_cap_probe1"),
        },
        "non_claims": [
            "no consciousness or selfhood inference",
            "no operational jailbreak content",
            "no stable SAE family from smoke data",
            "no Qwen VPD decomposition completed",
            "no Qwen-4B activation replication completed",
            "no 1T model loaded or run",
        ],
    }
    write_json(args.out, manifest)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(_report(manifest), encoding="utf-8", newline="\n")
    print(f"wrote mechanistic manifest to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
