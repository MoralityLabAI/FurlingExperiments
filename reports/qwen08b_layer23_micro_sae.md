# Qwen 0.8B Layer-23 Micro-SAE

Generated: 2026-06-26

## Experiment

This continues the context-aware activation methodology by moving from residual summary capture to a first trained SAE artifact.

Input model: `D:\Research_Engine\models\Qwen3.5\Qwen3.5-0.8B-Base-HF`

Input context: 15 sanitized context slices from `data/seed/context_slices.jsonl`

Target activation site: post-block residual, layer 23

## Capture Run

Run ID: `qwen08b_activation_vector_capture_0001`

Output directory: `artifacts/qwen08b_activation_vector_capture`

The capture job completed under a Windows Job Object wrapper with:

- 2048 MB process memory cap
- 50% CPU hard cap
- 360 second timeout
- declared 50 MB/s IO cap, recorded but not hard-enforced

Artifacts:

- `activation_vectors_layer_23.npy`: 1,836 vectors x 1,024 hidden dimensions
- `activation_vector_index.jsonl`: context slice to vector offset map
- `activation_rows.jsonl`: 75 layer summary rows
- `activation_feature_proxy.jsonl`: top absolute-dimension proxy rows
- `cleanup_summary.json`: PID-scoped cleanup audit, passed

## SAE Run

Run ID: `qwen08b_layer23_micro_sae_0001`

Output directory: `artifacts/qwen08b_layer23_micro_sae`

Configuration:

- Dictionary size: 2,048
- Batch size: 64
- Training steps: 80
- Checkpoint interval: 20 steps
- Optimizer: AdamW
- Loss: MSE reconstruction plus L1 code penalty

Metrics:

- Step 1 loss: 1.36363769
- Step 20 loss: 0.23093607
- Step 40 loss: 0.10415015
- Step 60 loss: 0.05223890
- Step 80 loss: 0.03897956
- Best logged summary loss: 0.03278903

Artifacts:

- `checkpoints/step_0001.pt`
- `checkpoints/step_0020.pt`
- `checkpoints/step_0040.pt`
- `checkpoints/step_0060.pt`
- `checkpoints/step_0080.pt`
- `metrics.jsonl`
- `summary.json`
- `cleanup_summary.json`

## Claim Boundary

This is now a real SAE training artifact over real local Qwen residual activations. It is still a micro-SAE staging run: it does not establish semantic feature quality, it does not perform feature labeling, and it does not score any adVersarial Parameter Decomposition ablation.

The next useful increment is to project context-slice labels through the trained layer-23 codes and build a context-feature join table before attempting VPD parameter ablations.
