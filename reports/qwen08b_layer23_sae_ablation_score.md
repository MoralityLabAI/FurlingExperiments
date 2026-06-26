# Qwen 0.8B Layer-23 SAE Ablation Score

Generated: 2026-06-26

## Experiment

This stage suppresses selected SAE features in activation space and scores the counterfactual reconstruction effect by VPD hypothesis. It is the bridge between context-aware SAE ranking and an eventual model-hook or parameter-subset VPD ablation.

Input artifacts:

- `artifacts/qwen08b_activation_vector_capture/activation_vectors_layer_23.npy`
- `artifacts/qwen08b_activation_vector_capture/activation_vector_index.jsonl`
- `artifacts/qwen08b_layer23_micro_sae/checkpoints/step_0080.pt`
- `artifacts/qwen08b_layer23_context_feature_join/vpd_feature_candidates.jsonl`

Run ID: `qwen08b_layer23_sae_ablation_score_0001`

## Resource Controls

The scoring run used the Windows Job Object wrapper:

- 2048 MB process memory cap
- 50% CPU hard cap
- 240 second timeout
- declared 50 MB/s IO cap, recorded but not hard-enforced

Cleanup passed with no lingering owned PIDs. The machine had unrelated training and llama.cpp jobs active, so this run did not attempt a heavier model-hook intervention.

## Outputs

Output directory: `artifacts/qwen08b_layer23_sae_ablation_score`

- `sae_feature_ablation_scores.jsonl`: 12 feature-level scores
- `sae_feature_ablation_by_slice.jsonl`: 180 slice-level scores
- `summary.json`: completed run manifest
- `cleanup_summary.json`: cleanup audit

## Strongest Scored Effects

Repair component:

- `qwen08b_l23_sae_0718`: signed effect separation `0.23002922`
- `qwen08b_l23_sae_0402`: signed effect separation `0.20089315`
- `qwen08b_l23_sae_0863`: signed effect separation `0.19600436`

Architecture component:

- `qwen08b_l23_sae_0075`: signed effect separation `0.14317316`
- `qwen08b_l23_sae_0334`: signed effect separation `-0.12584793`
- `qwen08b_l23_sae_1521`: signed effect separation `0.12552478`

Self-model component:

- `qwen08b_l23_sae_1102`: signed effect separation `0.12211850`
- `qwen08b_l23_sae_0077`: signed effect separation `0.11882465`
- `qwen08b_l23_sae_1718`: signed effect separation `0.11560857`

Boundary component:

- `qwen08b_l23_sae_0863`: signed effect separation `-0.11392163`
- `qwen08b_l23_sae_1989`: signed effect separation `0.10062462`
- `qwen08b_l23_sae_0045`: signed effect separation `0.09327864`

## Claim Boundary

This is an activation-space counterfactual score. It suppresses SAE feature contributions in reconstructed residual space, but it does not yet run the live model with hooks and does not score adVersarial Parameter Decomposition parameter subsets.

The next practical step is a narrow live-model hook test on `qwen08b_l23_sae_0718` for repair contexts, comparing baseline logits or short neutral labels against residual-direction suppression at layer 23.
