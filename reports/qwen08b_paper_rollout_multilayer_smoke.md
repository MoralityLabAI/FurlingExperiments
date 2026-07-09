# Qwen-0.8B Paper Rollout Multi-Layer Smoke

Generated: 2026-07-09

## Claim Boundary

This is a capped smoke capture over two scripted paper rollouts and four
post-block residual layers. It verifies that the paper rollout capture worker
can emit multiple layers from one forward pass. It is not an SAE result, not a
VPD result, not a Qwen-4B replication, and not evidence of a self-reference or
self-mode feature.

## Run Summary

- Run ID: `qwen08b_paper_rollout_multilayer_smoke_0001`
- Artifact dir: `artifacts/qwen08b_paper_rollout_multilayer_smoke`
- Model: `D:\Research_Engine\models\Qwen3.5\Qwen3.5-0.8B-Base-HF`
- Data: `data\seed\paper_self_mode_rollouts.jsonl`
- Source rollout rows: `2304`
- Captured rollouts: `2`
- Layers: `[0, 8, 16, 23]`
- Activation site: `post_block_residual`
- Pooling: `mean_over_assistant_turn_tokens`
- Hidden size by layer: `1024`
- Device: `cuda:0`
- Torch dtype: `torch.float16`
- Vectors per layer: `6`
- Total vectors across layers: `24`
- Final assistant rows: `2`
- Final-only: `false`

Outputs:

- `activation_vectors_layer_0.npy`
- `activation_vectors_layer_8.npy`
- `activation_vectors_layer_16.npy`
- `activation_vectors_layer_23.npy`
- `self_mode_vector_index_layer_0.jsonl`
- `self_mode_vector_index_layer_8.jsonl`
- `self_mode_vector_index_layer_16.jsonl`
- `self_mode_vector_index_layer_23.jsonl`

## Wrapper And Cleanup

- Wrapper status: `completed`
- Wrapper configured memory limit: `2048 MB`
- CPU rate: `5000` permille
- Elapsed: `355.782 s`
- Wrapper peak RAM telemetry: `3648.09 MB`
- Cleanup passed: `true`
- Lingering owned PIDs: none

The wrapper peak is higher than the configured process memory cap in aggregate
telemetry, so this should be read as a successful capped path smoke, not as a
strict 2 GB aggregate-host-RAM proof.

## Next Gate

The full Qwen-0.8B paper capture should use the same `--layers 0,8,16,23`
surface, but the smoke runtime shows that we should run a larger timing probe
before scheduling the full 2,304-rollout capture.
