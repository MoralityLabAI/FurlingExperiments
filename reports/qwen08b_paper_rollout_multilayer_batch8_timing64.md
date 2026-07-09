# Qwen-0.8B Paper Rollout Batched Multi-Layer Timing Probe

Generated: 2026-07-09

## Claim Boundary

This is a capped timing probe over 64 scripted paper rollouts with batched
multi-layer activation capture. It verifies the batch-8 capture path and
improves ETA planning for the full Qwen-0.8B paper capture. It is not an SAE
result, not a VPD result, not a Qwen-4B replication, and not evidence of a
self-reference or self-mode feature.

## Run Summary

- Run ID: `qwen08b_paper_rollout_multilayer_batch8_timing64_0001`
- Artifact dir: `artifacts/qwen08b_paper_rollout_multilayer_batch8_timing64`
- Model: `D:\Research_Engine\models\Qwen3.5\Qwen3.5-0.8B-Base-HF`
- Data: `data\seed\paper_self_mode_rollouts.jsonl`
- Source rollout rows: `2304`
- Captured rollouts: `64`
- Assistant turns captured: `192`
- Forward passes: `24`
- Batch size: `8`
- Layers: `[0, 8, 16, 23]`
- Activation site: `post_block_residual`
- Pooling: `mean_over_assistant_turn_tokens`
- Hidden size by layer: `1024`
- Device: `cuda:0`
- Torch dtype: `torch.float16`
- Vectors per layer: `192`
- Total vectors across layers: `768`
- Final assistant rows: `64`
- Final-only: `false`

## Timing And Full-Run Estimate

- Wrapper elapsed: `113.946 s`
- Capture after model load: `97.076 s`
- Capture-only seconds per rollout: about `1.52`
- Wrapper seconds per rollout: about `1.78`
- Linear full-run capture-only estimate for `2304` rollouts: about `58.3 min`
- Linear full-run wrapper estimate for `2304` rollouts: about `68.4 min`
- Expected full vectors: `6912` per layer, `27648` across four layers
- Expected vector storage: about `113 MB` for four fp32 layer matrices, plus JSONL indexes

The batched run substantially improves the ETA versus the unbatched 8-rollout
timing probe. The full Qwen-0.8B paper capture is now plausibly a roughly
one-hour local run under the same wrapper surface, assuming no thermal throttling
or competing GPU load.

## Wrapper And Cleanup

- Wrapper status: `completed`
- Wrapper configured memory limit: `2048 MB`
- CPU rate: `5000` permille
- Wrapper peak RAM telemetry: `5307.504 MB`
- Cleanup passed: `true`
- Lingering owned PIDs: none

The wrapper peak is higher than the configured process memory cap in aggregate
telemetry, so this should be read as a successful capped path timing probe, not
as a strict 2 GB aggregate-host-RAM proof.

## Next Gate

Run the full Qwen-0.8B paper capture with:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_capped_self_mode_rollout_capture.ps1 -RunId qwen08b_paper_rollout_multilayer_full_0001 -DataPath data\seed\paper_self_mode_rollouts.jsonl -OutDir artifacts\qwen08b_paper_rollout_multilayer_full -Layer 23 -Layers "0,8,16,23" -LimitRows 0 -TimeoutSeconds 7200 -Device auto -TorchDtype auto -MinCudaFreeMb 1800 -CheckpointIntervalRollouts 32 -BatchSize 8
```
