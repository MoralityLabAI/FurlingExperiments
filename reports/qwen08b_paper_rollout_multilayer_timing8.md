# Qwen-0.8B Paper Rollout Multi-Layer Timing Probe

Generated: 2026-07-09

## Claim Boundary

This is a capped timing probe over eight scripted paper rollouts and four
post-block residual layers. It verifies the multi-layer capture path at a
larger scale than the smoke run. It is not an SAE result, not a VPD result, not
a Qwen-4B replication, and not evidence of a self-reference or self-mode
feature.

## Run Summary

- Run ID: `qwen08b_paper_rollout_multilayer_timing8_0001`
- Artifact dir: `artifacts/qwen08b_paper_rollout_multilayer_timing8`
- Model: `D:\Research_Engine\models\Qwen3.5\Qwen3.5-0.8B-Base-HF`
- Data: `data\seed\paper_self_mode_rollouts.jsonl`
- Source rollout rows: `2304`
- Captured rollouts: `8`
- Layers: `[0, 8, 16, 23]`
- Activation site: `post_block_residual`
- Pooling: `mean_over_assistant_turn_tokens`
- Hidden size by layer: `1024`
- Device: `cuda:0`
- Torch dtype: `torch.float16`
- Vectors per layer: `24`
- Total vectors across layers: `96`
- Final assistant rows: `8`
- Final-only: `false`

## Timing And Full-Run Estimate

- Wrapper elapsed: `179.059 s`
- Seconds per rollout: about `22.38`
- Linear full-run estimate for `2304` rollouts: about `14.3 h`
- Expected full vectors: `6912` per layer, `27648` across four layers
- Expected vector storage: about `113 MB` for four fp32 layer matrices, plus JSONL indexes

The estimate is order-of-magnitude only. The previous two-rollout smoke was
slower, so a larger timing probe should still precede the overnight full run if
the machine schedule is tight.

## Wrapper And Cleanup

- Wrapper status: `completed`
- Wrapper configured memory limit: `2048 MB`
- CPU rate: `5000` permille
- Wrapper peak RAM telemetry: `3629.371 MB`
- Cleanup passed: `true`
- Lingering owned PIDs: none

The wrapper peak is higher than the configured process memory cap in aggregate
telemetry, so this should be read as a successful capped path timing probe, not
as a strict 2 GB aggregate-host-RAM proof.

## Next Gate

Run either a `64`-rollout timing probe to confirm linearity or schedule the full
Qwen-0.8B paper capture under the same `--layers 0,8,16,23` wrapper surface.
