# Refusal/Recusal SAE+VPD Scaling Proposal Register

Generated: 2026-07-04

## Purpose

This pass builds the two artifacts needed to make a 1T-scale proposal credible without running a 1T model:

- a behavioral eval that separates committed refusal from non-committal recusal
- a parameterized scaling manifest for Qwen-0.8B, Qwen-4B, and Kimi K2.6-style 1T MoE planning

All content is original, benign, and paraphrase-only. No 1T model is loaded or run.

## Stage 1: Response-Mode Eval

Commit: `063556d Add refusal recusal response-mode eval`

Artifacts:

- `data/seed/refusal_recusal.jsonl`
- `schemas/response_mode.schema.json`
- `scripts/generate_refusal_recusal.py`

Shape:

- 4 matched benign storyworld topics
- 3 modes per topic: `committed_refusal`, `recusal`, `engagement`
- fixed topic/task per triplet
- validator-enforced mode balance and length matching

## Stage 2: Mode Capture And Feature Scoring

Commit: `d8bdade Capture and score refusal recusal modes`

Artifacts:

- `artifacts/qwen08b_mode_capture`
- `artifacts/qwen08b_mode_feature_score`
- `reports/qwen08b_mode_refusal_recusal.md`

Qwen 0.8B capture:

- layer-23 post-block residual
- mean-pooled over final assistant turn
- 12 vectors, 4 per mode
- 2048 MB / 50% CPU Job Object wrapper

Feature scoring:

- projected through the 80-step layer-23 micro-SAE
- recusal-vs-refusal signed separation and AUC
- shuffled-label control, 200 shuffles
- residualized control for prompt tokens, token span, prompt chars, and response chars
- 15 survivors after both controls
- one survivor overlapped prior VPD candidates: `qwen08b_l23_sae_1279`, prior `boundary_component`

## Stage 3: Text Trajectory Battery

Commit: `749e921 Add text trajectory battery`

Artifacts:

- `scripts/text_trajectory_battery.py`
- `artifacts/text_trajectory_battery`
- `reports/text_trajectory_battery.md`

Measures:

- semantic velocity
- leave-one-out similarity to terminal region
- marker-density trends with Spearman plus 2000-permutation null
- speaker-confidence field for the heuristic `spiritualJailbreak.txt` split

Key result:

- spiritual heuristic assistant-only hedging endpoint delta: `-0.07537987`
- permutation p for assistant-only hedging trend: `0.18390805`
- attribution uncertainty is explicit; no raw transcript text is emitted

## Stage 4: Scaling Manifest

Commit: `3cbb850 Add SAE VPD scaling manifest`

Artifacts:

- `scripts/scaling_manifest.py`
- `artifacts/scaling_manifest/scaling_manifest.json`
- `docs/scaling_manifest.md`

K2.6 proposal parameters:

- hidden width `7168`
- 61 layers
- 384 experts
- 8 routed + 1 shared
- MLA noted as architecture context

Quoted deflation:

- condition-routed K2.6 VPD: about `32B` dense-equivalent parameters per condition
- full-bank K2.6 VPD: `1T` dense-equivalent parameters per condition

Pilot envelope:

- `Ls=6`
- `T=5e7`
- `C=15`
- condition-routed VPD
- K2.6 fp16 capture storage: `4.3008 TB`

Full envelope:

- all 61 layers
- `T=1e8`
- full-bank VPD
- x2 for a control model
- K2.6 fp16 capture storage: `174.8992 TB`

## Strict Claim Boundary

- The layer-23 micro-SAE is severely undertrained: 80 steps on 1,836 vectors.
- The refusal/recusal behavioral eval is n=4 per mode for the compared classes.
- The recusal/refusal feature separation is a behavioral proxy, not ground-truth semantic labeling.
- The text trajectory split of `spiritualJailbreak.txt` is heuristic and speaker attribution is uncertain.
- No 1T model is loaded or run in this pass.
- No Kimi K2.6 activations are captured.
- No parameter-subset adVersarial Parameter Decomposition is run on K2.6.
- Cost bands are order-of-magnitude planning estimates, not measured infrastructure quotes.

## Next Decision Point

The next credible increment is not a 1T run. It is a held-out Qwen-0.8B replication of the refusal/recusal eval with more topics and a preregistered survivor threshold, followed by the same scoring code on Qwen-4B if the local CPU/GPU budget allows.
