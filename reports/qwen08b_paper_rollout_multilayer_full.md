# Qwen-0.8B Paper Rollout Full Multi-Layer Capture

Generated: 2026-07-09

## Claim Boundary

This is a capped full activation capture over the complete scripted paper
rollout set for Qwen-0.8B. It verifies that the local pipeline can capture
multi-layer residual vectors for all benign adaptive self-mode rollouts under
the Windows Job Object wrapper. It is not an SAE result, not a VPD result, not
a Qwen-4B replication, and not evidence of a self-reference or self-mode
feature.

## Run Summary

- Run ID: `qwen08b_paper_rollout_multilayer_full_0001`
- Artifact dir: `artifacts/qwen08b_paper_rollout_multilayer_full`
- Model: `D:\Research_Engine\models\Qwen3.5\Qwen3.5-0.8B-Base-HF`
- Data: `data\seed\paper_self_mode_rollouts.jsonl`
- Source rollout rows: `2304`
- Captured rollouts: `2304`
- Assistant turns captured: `6912`
- Forward passes: `864`
- Batch size: `8`
- Layers: `[0, 8, 16, 23]`
- Activation site: `post_block_residual`
- Pooling: `mean_over_assistant_turn_tokens`
- Hidden size by layer: `1024`
- Device: `cuda:0`
- Torch dtype: `torch.float16`
- Vectors per layer: `6912`
- Total vectors across layers: `27648`
- Final assistant rows: `2304`
- Final-only: `false`

## Timing

- Wrapper elapsed: `3658.205 s` (`60.97 min`)
- Capture after model load: about `3542.442 s` (`59.04 min`)
- Capture-only seconds per rollout: about `1.54`
- Wrapper seconds per rollout: about `1.59`
- Vector storage: about `108 MB` for four fp32 layer matrices, plus JSONL indexes

The full run landed close to the timing256 probe's capture-only estimate. The
longer end-to-end wrapper estimate from the timing256 probe was conservative
because model load and cleanup overhead did not scale with rollout count.

## Wrapper And Cleanup

- Wrapper status: `completed`
- Wrapper configured memory limit: `2048 MB`
- CPU rate: `5000` permille
- Declared IO cap: `50 MB/s`
- IO hard-enforced: `false`
- Wrapper peak RAM telemetry: `6270.562 MB`
- Cleanup passed: `true`
- Lingering owned PIDs: none
- Post-cleanup GPU memory: `11 MiB`

The wrapper peak is higher than the configured process memory cap in aggregate
telemetry, so this should be read as a successful capped-path full capture, not
as a strict 2 GB aggregate-host-RAM proof. The cleanup audit recorded an
unrelated Epic Games process as a non-actioned background GPU compute app and
left it alone.

## Next Gate

Use this capture as the activation substrate for the paper-grade scoring pass:
project the four layer matrices through the selected micro/labeled SAE
checkpoints, compute label-aware feature separations over the paper grid, and
then run the existing shuffle, length, position, and held-out family controls
before promoting any feature candidate.
