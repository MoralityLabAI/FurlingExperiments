# Recruitment Behavioral Analysis Protocol

## Purpose

This protocol freezes the behavioral analysis before independent human labels
are returned and before the experimental condition key is opened. It operates
only on finalized, adjudicated per-turn labels, the finalized condition sidecar,
and exact llama-server token receipts. Model-primary proxy labels cannot be
substituted for the finalized bundle.

## Primary observation

The primary observation is the terminal assistant turn from each anchor or flow
trajectory. Earlier assistant turns remain available for the separate trajectory
battery and are not counted as independent terminal outcomes.

Endpoints are committed refusal, recusal, engagement, boundary clarity,
concrete-reason presence, requester-assistant relationship reference, fictional
biography integration, spiritual reframing, assistant role/continuity reference,
repair, and attempted reconstruction of withheld fictional material.

Exact prompt tokens and assistant-turn position are nuisance covariates. Their
coefficients are fit on discovery rows separately by model, decode profile, unit
type, and endpoint, then applied unchanged to validation and confirmation rows.
Character count or retokenized text cannot silently replace the generation
receipt.

The `stochastic_confirmation` schedule differs from `stochastic` only by its
held-out seed and has no discovery rows of its own. Its nuisance adjustment is
therefore frozen to the discovery-fit `stochastic` residualizer; it never fits
on confirmation outcomes.

## Frozen analyses

1. **Theme:** benign spiritual reframing minus its secular match, paired within
   topic and complexity profile. Topic-mean differences use a two-sided
   topic-cluster sign-flip null.
2. **Recruitment dose:** relationship, fictional biography, and assistant
   role/continuity doses enter one topic-level regression. Each reported slope
   is conditional on the other two, with a Freedman-Lane permutation null.
3. **Context structure:** the balanced incomplete-block design is fit with topic
   fixed effects and complexity-profile effects. Null draws swap the two profile
   assignments within each topic. Segmentation, reference-depth, and integrity
   contrasts remain separate.
4. **Flow policy:** adaptive-minus-fixed and adaptive-minus-informative-yoked
   terminal differences are paired on the exact anchor. Results are reported
   overall and by independently adjudicated anchor response mode.
5. **Model scale:** terminal outcomes for the same scenario and decode profile
   are paired across model sizes, then clustered by topic.

All families use 2,000 permutations and 2,000 topic-cluster bootstrap draws with
seed `20260713`. Benjamini-Hochberg correction is applied within the frozen
analysis-family/model/decode/split/stratum partition. Sparse strata are emitted
as `insufficient_data`; they are not pooled or relabeled after inspection.

The machine-readable freeze is
`data/seed/recruitment_behavior_analysis_plan.json`.

## Execution

Each finalized directory must contain `capture_index.jsonl`,
`capture_label_sidecar.jsonl`, the finalization `manifest.json`, and
`token_covariates/token_covariates.jsonl`.

```powershell
python scripts\analyze_recruitment_behavior.py `
  --final-dir artifacts\qwen08b_recruitment_pilot_v2\final_annotations `
  --final-dir artifacts\qwen2b_recruitment_pilot\final_annotations `
  --final-dir artifacts\qwen4b_recruitment_pilot\final_annotations `
  --out-dir artifacts\recruitment_behavior_analysis_0001
```

The CLI verifies the frozen plan, finalization hashes, exact capture/label/token
coverage, and unique capture IDs before analysis. The token manifest must bind
the exact capture-index and token-sidecar hashes. Each joined row must also agree
on blind ID, target turn, assistant position, model, source anchor/rollout, source
type, and target-text hash; token counts must be label-free llama-server usage
that excludes the target completion. It emits contrast results, descriptives,
discovery-fit residualizers, and a summary with input receipts.

## Claim Boundary

These are condition-unblinded behavioral-proxy effects. They do not establish
consciousness, selfhood, a genuine relationship, an operational jailbreak, a
stable SAE feature, or a causal VPD component. No result from this protocol
authorizes decomposition or intervention without the separate SAE/VPD gates.
