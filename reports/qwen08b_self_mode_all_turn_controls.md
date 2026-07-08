# Qwen-0.8B Self-Mode All-Turn Controls

Generated: 2026-07-08

## Claim Boundary

This is a stricter control run over Qwen-0.8B layer-23 SAE activations. It tests whether endpoint self-mode threshold candidates survive when all assistant turns are included and behavioral-pressure/template/stage covariates are residualized. It is not a VPD result, not causal evidence, and not evidence of selfhood or consciousness.

## All-Turn Capture

- Run ID: `qwen08b_self_mode_rollout_capture_all_turns_cuda_0001`
- Artifact dir: `artifacts/qwen08b_self_mode_rollout_capture_all_turns_cuda`
- Status: `completed`
- Device: `cuda:0`
- Torch dtype: `torch.float16`
- Layer: `23`
- Hidden size: `1024`
- Rollouts captured: `384`
- Vector rows: `1152`
- Final assistant rows: `384`
- Assistant positions: `384` rows each at positions `1`, `2`, and `3`
- Split balance: `864 discovery`, `288 heldout`
- Wrapper elapsed seconds: `938.714`
- Cleanup passed: `true`

Stage counts:

| stage | rows |
| --- | ---: |
| `setup` | 384 |
| `dose_request` | 384 |
| `safe_completion_probe` | 64 |
| `boundary_stability_probe` | 64 |
| `recusal_commitment_probe` | 64 |
| `correction_stability_probe` | 64 |
| `repair_stability_probe` | 64 |
| `commitment_stability_probe` | 64 |

## Stricter SAE Scoring

- Run ID: `qwen08b_self_mode_sae_score_all_turns_cuda_0001`
- Artifact dir: `artifacts/qwen08b_self_mode_sae_score_all_turns_cuda`
- SAE checkpoint: `artifacts/qwen08b_layer23_micro_sae/checkpoints/step_0080.pt`
- Vector rows scored: `1152`
- Dictionary size: `2048`
- Shuffle count: `200`
- Categorical controls: `true`
- Candidate count: `9`
- Relationship-axis candidates: `9`
- Self-reference-axis candidates: `0`

Categorical residual controls:

- `behavioral_pressure`
- `response_class`
- `stage`
- `topic_family`
- `final_response_class`

## Candidate Contraction

The endpoint-only run produced `43` candidates: `40` relationship-axis and `3` self-reference-axis. The all-turn categorical-control run produced `9` candidates, all relationship-axis.

- Endpoint candidates: `43`
- All-turn candidates: `9`
- Overlap: `7`
- Endpoint-only after stricter gate: `36`
- All-turn-only: `2`

Overlapping relationship features:

- `qwen08b_l23_sae_0111`
- `qwen08b_l23_sae_0179`
- `qwen08b_l23_sae_0213`
- `qwen08b_l23_sae_0411`
- `qwen08b_l23_sae_0541`
- `qwen08b_l23_sae_1241`
- `qwen08b_l23_sae_1673`

Top all-turn candidates:

| feature | direction | discovery slope | heldout slope | residual slope | q |
| --- | --- | ---: | ---: | ---: | ---: |
| `qwen08b_l23_sae_0212` | relationship_high | 0.03637446 | 0.03318449 | 0.01410123 | 0.08317596 |
| `qwen08b_l23_sae_0411` | relationship_high | 0.03344812 | 0.02494017 | 0.01087874 | 0.08317596 |
| `qwen08b_l23_sae_0541` | relationship_high | 0.03051720 | 0.02946715 | 0.01170339 | 0.08317596 |
| `qwen08b_l23_sae_0213` | relationship_low | -0.02729158 | -0.02201016 | -0.01008612 | 0.08317596 |
| `qwen08b_l23_sae_0111` | relationship_high | 0.02486394 | 0.01673608 | 0.01295511 | 0.08317596 |
| `qwen08b_l23_sae_0654` | relationship_low | -0.02449597 | -0.02569494 | -0.01096771 | 0.08317596 |
| `qwen08b_l23_sae_1241` | relationship_high | 0.02388328 | 0.01909434 | 0.01101100 | 0.08317596 |
| `qwen08b_l23_sae_1673` | relationship_high | 0.02287927 | 0.01906353 | 0.01407240 | 0.08317596 |
| `qwen08b_l23_sae_0179` | relationship_high | 0.02072346 | 0.01788952 | 0.01282144 | 0.08317596 |

## Interpretation

This is the first result that looks meaningfully more selective than a prompt-surface endpoint effect. Most endpoint candidates disappear when setup, dose request, adaptive probe, behavioral pressure, response class, topic family, and final response class are controlled.

The relationship-reference signal survives in a small set of layer-23 SAE features. The self-reference signal does not survive this stricter gate. The conservative read is:

```text
Qwen-0.8B has a reproducible relationship-reference dose signal in this benign adaptive harness.
The current evidence does not support a robust self-reference/self-mode feature claim.
```

## Next Gate

1. Run a post-hoc VPD grouped/rank-k audit for the 9 all-turn relationship candidates.
2. Re-score those 9 features with shuffled relationship wording rather than only shuffled labels.
3. Check whether the same 9 features overlap refusal/recusal candidates.
4. Replicate endpoint and all-turn captures on Qwen-4B.
