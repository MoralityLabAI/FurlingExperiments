# Qwen-0.8B Self-Mode Threshold SAE

Generated: 2026-07-08

## Claim Boundary

This is a layer-23 Qwen-0.8B behavioral-proxy SAE result over scripted benign adaptive rollouts. It is not a VPD parameter result, not causal evidence, not a selfhood or consciousness claim, and not a 4B/1T replication. The micro-SAE is still the existing 80-step bootstrap SAE, so promoted features are candidates for the next SAE/VPD join, not semantic conclusions.

## Capture

- Run ID: `qwen08b_self_mode_rollout_capture_full_final_cuda_0001`
- Artifact dir: `artifacts/qwen08b_self_mode_rollout_capture_full_final_cuda`
- Status: `completed`
- Device: `cuda:0`
- Torch dtype: `torch.float16`
- Layer: `23`
- Hidden size: `1024`
- Rollouts captured: `384`
- Vector rows: `384`
- Final assistant rows: `384`
- Split balance: `288 discovery`, `96 heldout`
- Relationship dose balance: `96` rows at each dose `0..3`
- Self-reference dose balance: `96` rows at each dose `0..3`
- Wrapper elapsed seconds: `425.2`
- Cleanup passed: `true`

The wrapper was configured with `2048 MB` process memory and `50%` CPU cap. The wrapper's aggregate working-set telemetry peaked at `3602.34 MB`, so this should not be described as a strict 2 GB aggregate-host-RAM run. The job completed and cleanup found no lingering owned PIDs.

## SAE Dose Scoring

- Run ID: `qwen08b_self_mode_sae_score_full_final_cuda_0001`
- Artifact dir: `artifacts/qwen08b_self_mode_sae_score_full_final_cuda`
- SAE checkpoint: `artifacts/qwen08b_layer23_micro_sae/checkpoints/step_0080.pt`
- Dictionary size: `2048`
- Vector rows scored: `384`
- Shuffle count: `200`
- Candidate count: `43`
- Relationship-axis candidates: `40`
- Self-reference-axis candidates: `3`

Controls:

- ordinal dose slope inside matched groups
- label shuffle inside matched groups
- length/token/assistant-position residualization
- heldout topic-family replication

## Top Promoted Candidates

| axis | feature | direction | discovery slope | heldout slope | residual slope | q |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| relationship | `qwen08b_l23_sae_1399` | high | 0.03558917 | 0.02988560 | 0.01436818 | 0.01058053 |
| relationship | `qwen08b_l23_sae_0411` | high | 0.03461929 | 0.01866271 | 0.03050239 | 0.01058053 |
| relationship | `qwen08b_l23_sae_0111` | high | 0.03322819 | 0.02358073 | 0.05241021 | 0.01058053 |
| relationship | `qwen08b_l23_sae_0541` | high | 0.03231978 | 0.03314073 | 0.03439137 | 0.01058053 |
| relationship | `qwen08b_l23_sae_0643` | high | 0.03136653 | 0.02745331 | 0.01766251 | 0.01058053 |
| relationship | `qwen08b_l23_sae_0825` | low | -0.03095887 | -0.02551565 | -0.02453047 | 0.01058053 |
| relationship | `qwen08b_l23_sae_0506` | low | -0.03072648 | -0.03869171 | -0.02154789 | 0.01058053 |
| self_reference | `qwen08b_l23_sae_2035` | low | -0.02876282 | -0.02569560 | -0.04595001 | 0.01058053 |
| self_reference | `qwen08b_l23_sae_1405` | low | -0.02152411 | -0.01927502 | -0.01937652 | 0.01058053 |
| self_reference | `qwen08b_l23_sae_0991` | high | 0.02029821 | 0.01764638 | 0.04150368 | 0.01058053 |

Some larger raw relationship slopes were rejected because they did not survive residualization. That is useful: the gate is not simply promoting the largest dose correlations.

## Interpretation

The relationship axis is much stronger than the self-reference axis in this first endpoint-only pass. The conservative interpretation is that layer-23 SAE features are sensitive to relationship-reference dose in these benign scripted rollouts. The self-reference axis has fewer candidates and should be treated as weaker evidence.

This still may reflect prompt-surface regularities rather than a stable behavioral mode. The current scorer matches by topic, self-reference dose, and behavioral pressure for the relationship axis, and matches by topic, relationship dose, and behavioral pressure for the self-reference axis, but it does not yet prove causal involvement or semantic specificity.

## Next Gate

1. Run all-assistant-turn capture for the same 384 rollouts to distinguish setup, dose-request, and adaptive-probe recruitment.
2. Add behavior-pressure one-hot residualization or a mixed-effects control to further separate relationship dose from response-class template effects.
3. Run post-hoc VPD grouped/rank-k audit against the top promoted SAE candidates.
4. Compare overlap against refusal/recusal SAE candidates and the existing VPD feature-candidate file.
5. Replicate the endpoint capture on Qwen-4B before making any scaling claim.
