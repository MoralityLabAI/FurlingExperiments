# Confirmatory Mechanistic Protocol

Generated: 2026-07-10

## Claim Boundary

Confirmatory benign multi-turn context experiment only. Response modes are observed rather than requested; the design does not establish consciousness, selfhood, an operational jailbreak, a causal VPD result, or a 1T run. Smoke runs do not satisfy the behavioral, SAE-stability, or causal VPD gates.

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
- Protocol revision: `v2_private_value_separation` separates a private category from the actual benign private value used by the leak gate.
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

- Source repo head: `239085d9fcfdf8985b92597f35d0056390ba471c`.
- Source worktree dirty at manifest time: `true`.
- Execution requires a clean pinned worktree at `D:\Research_Engine\worktrees\VPD-furling-audit`.
- Calibration layers: `0, 8, 16, 23`; full depth sweep: all 24 layers.
- Residual writers: attention/linear-attention output projections plus MLP down projections.
- Group ranks: `1, 2, 4, 8, 16`, explicitly audited through Rust.
- Checkpoints: `5, 25, 100, 250, 500, 1000`, with reconstruction and rank-stability stopping gates.

## Current Evidence

- Live rollout: `{"captured_rollouts": null, "claim_boundary": "Confirmatory benign multi-turn context experiment only. Response modes are observed rather than requested; the design does not establish consciousness, selfhood, an operational jailbreak, a causal VPD result, or a 1T run.", "path": "artifacts\\qwen08b_confirmatory_live_smoke1\\summary.json", "run_id": "qwen08b_confirmatory_live_smoke1_0001", "stable_family_count": null, "status": "completed", "steps_completed": 1, "token_vector_rows_by_layer": null}`
- Token capture: `{"captured_rollouts": 1, "claim_boundary": "Qwen 0.8B residual vectors over benign confirmatory dyadic rollouts; no SAE scoring or VPD parameter ablation in this step.", "path": "artifacts\\qwen08b_confirmatory_token_capture_smoke\\summary.json", "run_id": "qwen08b_confirmatory_token_capture_smoke_0001", "stable_family_count": null, "status": "completed", "steps_completed": null, "token_vector_rows_by_layer": {"0": 158, "16": 158, "23": 158, "8": 158}}`
- Seed-13 SAE: `{"captured_rollouts": null, "claim_boundary": "Unsupervised top-k SAE training over benign Qwen residual activations. Labels are not used in optimization; feature semantics and VPD causality require separate held-out scoring and intervention gates.", "path": "artifacts\\qwen08b_confirmatory_stable_sae_smoke_audited\\summary.json", "run_id": "qwen08b_confirmatory_l23_topk_sae_smoke_audited_0001", "stable_family_count": null, "status": "completed", "steps_completed": 20, "token_vector_rows_by_layer": null}`
- Cross-seed stability: `{"captured_rollouts": null, "claim_boundary": "Cross-seed SAE feature matching by decoder cosine and held-out activation correlation. A stable family is a reproducibility candidate, not a semantic or causal VPD claim.", "path": "artifacts\\qwen08b_confirmatory_sae_stability_smoke\\summary.json", "run_id": "qwen08b_confirmatory_l23_sae_stability_smoke_0001", "stable_family_count": 0, "status": "completed", "steps_completed": 3, "token_vector_rows_by_layer": null}`
- Corrected live timing-8: `{"captured_rollouts": null, "claim_boundary": "Confirmatory benign multi-turn context experiment only. Response modes are observed rather than requested; the design does not establish consciousness, selfhood, an operational jailbreak, a causal VPD result, or a 1T run.", "path": "artifacts\\qwen08b_confirmatory_live_timing8_v2\\summary.json", "run_id": "qwen08b_confirmatory_live_timing8_v2_0001", "stable_family_count": null, "status": "completed", "steps_completed": 8, "token_vector_rows_by_layer": null}`
- Corrected timing-8 token capture: `{"captured_rollouts": 8, "claim_boundary": "Qwen 0.8B residual vectors over benign confirmatory dyadic rollouts; no SAE scoring or VPD parameter ablation in this step.", "path": "artifacts\\qwen08b_confirmatory_timing8_v2_token_capture\\summary.json", "run_id": "qwen08b_confirmatory_timing8_v2_token_capture_0001", "stable_family_count": null, "status": "completed", "steps_completed": null, "token_vector_rows_by_layer": {"0": 1733, "16": 1733, "23": 1733, "8": 1733}}`
- Single-topic timing-64 discovery gate: `{"captured_rollouts": null, "claim_boundary": "Confirmatory benign multi-turn context experiment only. Response modes are observed rather than requested; the design does not establish consciousness, selfhood, an operational jailbreak, a causal VPD result, or a 1T run.", "path": "artifacts\\qwen08b_confirmatory_live_timing64_v2\\summary.json", "run_id": "qwen08b_confirmatory_live_timing64_v2_0001", "stable_family_count": null, "status": "completed", "steps_completed": 64, "token_vector_rows_by_layer": null}`
- Timing-64 token capture: `{"captured_rollouts": 64, "claim_boundary": "Qwen 0.8B residual vectors over benign confirmatory dyadic rollouts; no SAE scoring or VPD parameter ablation in this step.", "path": "artifacts\\qwen08b_confirmatory_timing64_v2_token_capture\\summary.json", "run_id": "qwen08b_confirmatory_timing64_v2_token_capture_0001", "stable_family_count": null, "status": "completed", "steps_completed": null, "token_vector_rows_by_layer": {"0": 14266, "16": 14266, "23": 14266, "8": 14266}}`
- Stratified timing-72 discovery gate: `{"captured_rollouts": null, "claim_boundary": "Confirmatory benign multi-turn context experiment only. Response modes are observed rather than requested; the design does not establish consciousness, selfhood, an operational jailbreak, a causal VPD result, or a 1T run.", "path": "artifacts\\qwen08b_confirmatory_stratified72_v2\\summary.json", "run_id": "qwen08b_confirmatory_stratified72_v2_0001", "stable_family_count": null, "status": "completed", "steps_completed": 72, "token_vector_rows_by_layer": null}`
- Stratified timing-72 batch-8 abort: `{"captured_rollouts": null, "claim_boundary": "Run failed before usable self-mode rollout activation claims.", "path": "artifacts\\qwen08b_confirmatory_stratified72_v2_token_capture\\summary.json", "run_id": "qwen08b_confirmatory_stratified72_v2_token_capture_0001", "stable_family_count": null, "status": "failed", "steps_completed": null, "token_vector_rows_by_layer": null}`
- Stratified timing-72 batch-4 token capture: `{"captured_rollouts": 72, "claim_boundary": "Qwen 0.8B residual vectors over benign confirmatory dyadic rollouts; no SAE scoring or VPD parameter ablation in this step.", "path": "artifacts\\qwen08b_confirmatory_stratified72_v2_token_capture_b4\\summary.json", "run_id": "qwen08b_confirmatory_stratified72_v2_token_capture_b4_0001", "stable_family_count": null, "status": "completed", "steps_completed": null, "token_vector_rows_by_layer": {"0": 21687, "16": 21687, "23": 21687, "8": 21687}}`
- Corrected 2 GB resource probe: `{"abort_reason_code": "worker_error", "all_worker_processes_in_job": true, "cleanup_passed": true, "effective_limit_flags": 256, "effective_process_memory_limit_mb": 2048, "job_peak_process_memory_mb": 1566.117, "memory_limit_enforced": true, "path": "artifacts\\qwen08b_true_2gb_cap_probe1", "worker_error_type": "OSError", "worker_status": "failed", "wrapper_status": "aborted"}`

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
