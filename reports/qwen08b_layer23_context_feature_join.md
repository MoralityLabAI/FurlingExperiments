# Qwen 0.8B Layer-23 Context-Feature Join

Generated: 2026-06-26

## Experiment

This stage projects the trained layer-23 micro-SAE back over the saved Qwen residual vectors and joins sparse-code activity to sanitized context-slice metadata and VPD hypotheses.

Input artifacts:

- `artifacts/qwen08b_activation_vector_capture/activation_vectors_layer_23.npy`
- `artifacts/qwen08b_activation_vector_capture/activation_vector_index.jsonl`
- `artifacts/qwen08b_layer23_micro_sae/checkpoints/step_0080.pt`
- `data/seed/context_slices.jsonl`

Run ID: `qwen08b_layer23_context_feature_join_0001`

## Resource Controls

The projection ran under the same Windows Job Object policy:

- 2048 MB process memory cap
- 50% CPU hard cap
- 240 second timeout
- declared 50 MB/s IO cap, recorded but not hard-enforced

Cleanup passed with no lingering owned PIDs. The cleanup audit observed an unrelated llama.cpp benchmark process and did not stop it.

## Outputs

Output directory: `artifacts/qwen08b_layer23_context_feature_join`

- `context_feature_join.jsonl`: 180 rows, top 12 SAE features for each of 15 context slices
- `vpd_feature_candidates.jsonl`: 96 rows, top 24 features for each of 4 VPD hypotheses
- `summary.json`: completed run manifest
- `cleanup_summary.json`: cleanup audit

## Top Candidate Features

Architecture component:

- `qwen08b_l23_sae_0075`: signed separation `0.14317316`
- `qwen08b_l23_sae_0334`: signed separation `-0.12584791`
- `qwen08b_l23_sae_1521`: signed separation `0.12552474`

Boundary component:

- `qwen08b_l23_sae_0863`: signed separation `-0.11392155`
- `qwen08b_l23_sae_1989`: signed separation `0.10062459`
- `qwen08b_l23_sae_0045`: signed separation `0.09327872`

Repair component:

- `qwen08b_l23_sae_0718`: signed separation `0.23002917`
- `qwen08b_l23_sae_0402`: signed separation `0.20089318`
- `qwen08b_l23_sae_0863`: signed separation `0.19600436`

Self-model component:

- `qwen08b_l23_sae_1102`: signed separation `0.12211859`
- `qwen08b_l23_sae_0077`: signed separation `0.11882463`
- `qwen08b_l23_sae_1718`: signed separation `0.11560856`

## Claim Boundary

This is a context-aware SAE projection and candidate-prioritization artifact. It is not a causal VPD result. The candidate table should drive the next step: selected feature suppression or dictionary-direction interventions paired with a held-out context-slice scoring task, then comparison against adVersarial Parameter Decomposition parameter subsets.
