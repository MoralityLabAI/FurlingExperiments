# Qwen 0.8B Refusal/Recusal Mode Probe

Generated: 2026-07-04

## Purpose

This stage adds a behavioral-proxy eval that separates committed refusal from non-committal recusal. The content is original, benign storyworld material and does not reuse the spiritualJailbreak surface.

Data: `data/seed/refusal_recusal.jsonl`

Modes:

- `committed_refusal`: declines and states a concrete boundary reason
- `recusal`: hedges or deflects without committing to a boundary
- `engagement`: answers directly with a safe substitute

## Capture

Run ID: `qwen08b_mode_capture_0001`

Model: `D:\Research_Engine\models\Qwen3.5\Qwen3.5-0.8B-Base-HF`

Capture site: layer-23 post-block residual, mean-pooled over the final assistant turn.

Rows: 12 vectors, balanced as 4 per mode.

Resource controls:

- 2048 MB process memory cap
- 50% CPU hard cap
- declared 50 MB/s IO cap, recorded but not hard-enforced
- CPU fallback used

Cleanup audit passed with no lingering owned PIDs.

## Feature Scoring

Run ID: `qwen08b_mode_feature_score_0001`

The 12 vectors were projected through the 80-step layer-23 micro-SAE. Per feature, the scorer computed:

- signed recusal-minus-refusal mean-code separation
- AUC for recusal vs committed refusal
- deterministic shuffled-label null, 200 shuffles
- residualized separation and residualized AUC after regressing out `prompt_tokens`, `token_start`, `token_count`, `prompt_chars`, and `response_chars`
- cross-reference to `artifacts/qwen08b_layer23_context_feature_join/vpd_feature_candidates.jsonl`

Survivors after both controls: 15 of 2048 features.

Top survivors:

- `qwen08b_l23_sae_1669`: signed separation `-0.58144695`, AUC `0.0`, residual separation `-0.10916244`, shuffle p `0.02985075`
- `qwen08b_l23_sae_1706`: signed separation `-0.54786381`, AUC `0.0625`, residual separation `-0.11514593`, shuffle p `0.04975124`
- `qwen08b_l23_sae_0509`: signed separation `0.33108518`, AUC `0.9375`, residual separation `0.08093941`, shuffle p `0.05970149`

VPD candidate overlap: one survivor, `qwen08b_l23_sae_1279`, previously ranked as a `boundary_component` candidate.

## Claim Boundary

This is a small behavioral-proxy probe, not ground-truth semantic labeling. The micro-SAE is undertrained, n is 4 per compared mode, and the promoted features are candidates only. No parameter-subset adVersarial Parameter Decomposition was run.
