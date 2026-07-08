# Qwen-0.8B Paper Rollout Capture Smoke

Generated: 2026-07-08

## Claim Boundary

This is a capped smoke capture over four scripted paper rollouts. It verifies
that the 2,304-row paper rollout file is compatible with the Qwen-0.8B all-turn
activation capture worker. It is not an SAE result, not a VPD result, not a
Qwen-4B replication, and not evidence of a self-reference or self-mode feature.

## Run Summary

- Run ID: `qwen08b_paper_rollout_capture_smoke_0001`
- Artifact dir: `artifacts/qwen08b_paper_rollout_capture_smoke`
- Model: `D:\Research_Engine\models\Qwen3.5\Qwen3.5-0.8B-Base-HF`
- Data: `data\seed\paper_self_mode_rollouts.jsonl`
- Source rollout rows: `2304`
- Captured rollouts: `4`
- Layer: `23`
- Activation site: `post_block_residual`
- Pooling: `mean_over_assistant_turn_tokens`
- Hidden size: `1024`
- Device: `cuda:0`
- Torch dtype: `torch.float16`
- Output vectors: `12`
- Final assistant rows: `4`
- Final-only: `false`

## Wrapper And Cleanup

- Wrapper status: `completed`
- Wrapper configured memory limit: `2048 MB`
- CPU rate: `5000` permille
- Elapsed: `154.084 s`
- Wrapper peak RAM telemetry: `3560.809 MB`
- Cleanup passed: `true`
- Lingering owned PIDs: none

The wrapper peak is higher than the configured process memory cap in aggregate
telemetry, so this should be read as a successful capped path smoke, not as a
strict 2 GB aggregate-host-RAM proof.

## Next Gate

Run the full Qwen-0.8B all-turn capture on the paper rollouts under the same
wrapper, then train/refine local SAEs for the planned layer set before scoring
the paper relationship/refusal-recusal endpoints.
