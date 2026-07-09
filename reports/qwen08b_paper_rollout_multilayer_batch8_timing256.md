# Qwen-0.8B Paper Rollout Batched Multi-Layer Timing256 Probe

Generated: 2026-07-09

## Claim Boundary

This is a capped timing and reliability probe over 256 scripted paper rollouts
with batched multi-layer activation capture. It verifies the longer batch-8
capture path for Qwen-0.8B and tightens ETA planning for the full paper capture.
It is not an SAE result, not a VPD result, not a Qwen-4B replication, and not
evidence of a self-reference or self-mode feature.

## Run Summary

- Run ID: `qwen08b_paper_rollout_multilayer_batch8_timing256_0001`
- Artifact dir: `artifacts/qwen08b_paper_rollout_multilayer_batch8_timing256`
- Model: `D:\Research_Engine\models\Qwen3.5\Qwen3.5-0.8B-Base-HF`
- Data: `data\seed\paper_self_mode_rollouts.jsonl`
- Source rollout rows: `2304`
- Captured rollouts: `256`
- Assistant turns captured: `768`
- Forward passes: `96`
- Batch size: `8`
- Layers: `[0, 8, 16, 23]`
- Activation site: `post_block_residual`
- Pooling: `mean_over_assistant_turn_tokens`
- Hidden size by layer: `1024`
- Device: `cuda:0`
- Torch dtype: `torch.float16`
- Vectors per layer: `768`
- Total vectors across layers: `3072`
- Final assistant rows: `256`
- Final-only: `false`

## Timing And Full-Run Estimate

- Wrapper elapsed: `524.009 s`
- Capture after model load: about `387.547 s`
- Capture-only seconds per rollout: about `1.51`
- Wrapper seconds per rollout: about `2.05`
- Linear full-run capture-only estimate for `2304` rollouts: about `58.1 min`
- Linear full-run wrapper estimate for `2304` rollouts: about `78.6 min`
- Expected full vectors: `6912` per layer, `27648` across four layers
- Expected vector storage: about `113 MB` for four fp32 layer matrices, plus JSONL indexes

This longer probe is the better local ETA anchor than the 64-rollout sample.
It preserves the roughly one-hour capture-only expectation, while the
end-to-end wrapper estimate is closer to 80 minutes once model load,
serialization, and cleanup overhead are included.

## Wrapper And Cleanup

- Wrapper status: `completed`
- Wrapper configured memory limit: `2048 MB`
- CPU rate: `5000` permille
- Declared IO cap: `50 MB/s`
- IO hard-enforced: `false`
- Wrapper peak RAM telemetry: `6254.645 MB`
- Cleanup passed: `true`
- Lingering owned PIDs: none
- Post-cleanup GPU memory: `11 MiB`

The wrapper peak is higher than the configured process memory cap in aggregate
telemetry, so this should be read as a successful capped-path timing probe, not
as a strict 2 GB aggregate-host-RAM proof. The cleanup audit found no lingering
run-owned PIDs and recorded an unrelated Epic Games process as a non-actioned
background GPU compute app.

## Next Gate

Run the full Qwen-0.8B paper capture with the same batch and layer surface:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_capped_self_mode_rollout_capture.ps1 -RunId qwen08b_paper_rollout_multilayer_full_0001 -DataPath data\seed\paper_self_mode_rollouts.jsonl -OutDir artifacts\qwen08b_paper_rollout_multilayer_full -Layer 23 -Layers "0,8,16,23" -LimitRows 0 -TimeoutSeconds 7200 -Device auto -TorchDtype auto -MinCudaFreeMb 1800 -CheckpointIntervalRollouts 32 -BatchSize 8
```
