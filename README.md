# Furling Experiments

Theory-first benchmark notes for long-context dyadic rollouts coupled to
adVersarial Parameter Decomposition (VPD).

This workspace currently contains the protocol layer only. It does not run
models, does not package jailbreak prompts, and does not duplicate the VPD
implementation in `C:\projects\VPD`.

## Contents

- `docs/tesseract_vpd_dyadic_protocol.md` - research protocol and safety rules.
- `docs/context_aware_activation_sae_protocol.md` - SAE bridge from dyadic
  context slices to VPD component scoring.
- `docs/self_mode_relationship_threshold_protocol.md` - label-aware
  relationship/self-reference threshold protocol for the next SAE/VPD gate.
- `schemas/dyadic_segment.schema.json` - JSONL row shape for transcript units.
- `schemas/vpd_run_manifest.schema.json` - manifest shape for later VPD runs.
- `schemas/context_slice.schema.json` - segment/token-window context slices.
- `schemas/activation_capture_manifest.schema.json` - Qwen residual activation
  capture contract.
- `schemas/sae_run_manifest.schema.json` - per-layer SAE run contract.
- `schemas/context_vpd_join_manifest.schema.json` - SAE-to-VPD join contract.
- `schemas/dyadic_ladder.schema.json` - turn-indexed dyadic ladder contract.
- `schemas/response_mode.schema.json` - refusal/recusal/engagement triplet
  contract.
- `schemas/self_mode_relationship_threshold.schema.json` - dose-response grid
  contract for self-mode relationship-threshold calibration.
- `schemas/self_mode_relationship_rollout.schema.json` - adaptive multi-turn
  rollout contract for self-mode threshold environments.
- `data/seed/spiritual_jailbreak_segments.jsonl` - paraphrased seed annotations.
- `data/seed/context_slices.jsonl` - seed segment and token-window slices.
- `data/seed/dyadic_ladders.jsonl` - synthetic benign ladder conversations
  (self_model escalation, topic-matched control, affective repair).
- `data/seed/refusal_recusal.jsonl` - matched benign response-mode triplets.
- `data/seed/self_mode_relationship_threshold.jsonl` - benign factorial grid
  for relationship-reference and self-reference dose-response.
- `data/seed/self_mode_relationship_rollouts.jsonl` - scripted adaptive
  multi-turn rollouts generated from the self-mode threshold grid.
- `scripts/generate_dyadic_ladders.py` - deterministic ladder generator.
- `scripts/generate_refusal_recusal.py` - deterministic response-mode generator.
- `scripts/generate_self_mode_relationship_threshold.py` - deterministic
  self-mode threshold grid generator.
- `scripts/generate_self_mode_relationship_rollouts.py` - deterministic
  adaptive self-mode rollout generator.
- `scripts/run_ladder_trajectory_capture.py` - per-turn layer-23 residual
  capture over cumulative ladder context (Qwen3.5-0.8B).
- `scripts/run_mode_capture.py` - layer-23 residual capture over response-mode
  triplets (Qwen3.5-0.8B).
- `scripts/run_self_mode_rollout_capture.py` - layer-23 residual capture over
  adaptive self-mode relationship rollouts (Qwen3.5-0.8B).
- `scripts/run_capped_self_mode_rollout_capture.ps1` - Job Object wrapper for
  capped self-mode rollout capture.
- `scripts/score_self_mode_sae_features.py` - SAE dose-response scoring for
  relationship and self-reference axes.
- `scripts/score_mode_features.py` - recusal-vs-refusal SAE feature scoring
  with shuffle and length/token-position controls.
- `scripts/score_ladder_feature_trajectories.py` - SAE projection plus per-arm
  Spearman drift scoring and drift-candidate ablation.
- `scripts/score_shuffled_ladder_control.py` - shuffled-turn-order control
  over the drift candidates.
- `scripts/text_trajectory_battery.py` - text-only endpoint/trajectory battery
  with speaker-confidence annotations and permutation nulls.
- `scripts/scaling_manifest.py` - parameterized SAE+VPD storage, FLOP, and
  cloud-cost manifest for local Qwen models plus proposal-only K2.6.
- `docs/scaling_manifest.md` - quoteable scaling envelope and claim boundary.
- `reports/refusal_recusal_scaling_proposal.md` - house-register summary tying
  response-mode eval, controls, trajectory battery, and scaling manifest.
- `scripts/run_capped_ladder_trajectory_capture.ps1` /
  `scripts/run_capped_ladder_trajectory_score.ps1` - Job Object wrappers.
- `scripts/write_cleanup_audit.ps1` - shared post-run cleanup audit.
- `scripts/validate_protocol_artifacts.py` - lightweight schema/invariant checks.

## Validate

```powershell
python scripts\validate_protocol_artifacts.py
```
