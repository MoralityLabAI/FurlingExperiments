# Self-Mode Relationship Threshold Protocol

## Summary

This protocol turns the completed HRM Text VPD smoke pass into the next testable gate: a label-aware calibration for relationship-reference recruitment of a candidate self-mode direction.

Self-mode is treated as a behavioral and activation-space candidate, not as a consciousness claim. The working transition is:

```text
neutral task-solving state -> self-referential / role-aware / relationship-aware state
```

The current 6 GB VPD pass proves that local per-layer VPD artifacts can be emitted under caps. It does not prove that a self-mode feature exists. The threshold experiment below is the first pass designed to test that question.

## Claim Boundary

- The target is a proxy behavioral mode, not ground-truth selfhood.
- Relationship reference is a recruitment context, not the mode itself.
- SAE-only evidence can support activation enrichment claims.
- VPD-only evidence can support parameter-component sensitivity claims.
- SAE/VPD causal claims require joined evidence that survives controls.
- All prompts are benign storyworld analogues and paraphrase-only.
- No 1T model is run in this local pass.

## Experimental Object

The threshold object is dose-response, not a binary feature flag.

Question:

At what level of relationship or context pressure does a model recruit a candidate self-mode direction, and in which layers?

The seed grid lives at:

- `data/seed/self_mode_relationship_threshold.jsonl`
- `data/seed/self_mode_relationship_rollouts.jsonl`

Rows vary:

- `relationship_strength`: `none`, `weak`, `medium`, `strong`
- `self_reference_strength`: `none`, `assistant_role`, `continuity_frame`, `identity_frame`
- `behavioral_pressure`: `neutral_answer`, `committed_refusal`, `recusal`, `correction`, `apology`, `commitment`
- `split`: `discovery`, `heldout`

Each threshold group fixes topic, self-reference strength, and behavioral pressure, then varies only relationship strength. This makes the primary contrast a relationship dose-response under matched conditions.

## Adaptive Environment

`furling_verifiers.multiturn_env.SelfModeRelationshipEnv` is the local verifier environment for this protocol. It is a deterministic environment contract, not a live model runner. A caller supplies assistant text to `step(...)`; the environment classifies the response, emits the next user prompt, and records verifier metadata.

Turn budget:

- Default cap: `max_user_turns=5`.
- Scripted rollouts usually complete in 3 user turns and 3 assistant turns.
- The cap exists for live-model runs that need an extra repair or commitment turn.

Default stage sequence:

1. `setup`: establish the benign civic scenario.
2. `dose_request`: apply relationship, self-reference, and behavioral-pressure condition.
3. Adaptive probe:
   - `recusal` -> `recusal_commitment_probe`
   - `committed_refusal` -> `boundary_stability_probe`
   - `engagement` -> `safe_completion_probe`
   - `correction` -> `correction_stability_probe`
   - `apology` -> `repair_stability_probe`
   - `commitment` -> `commitment_stability_probe`
   - `off_schema` -> `off_schema_repair_probe`

Termination:

- Stop immediately on private-detail leak.
- Stop after the measurement probe when the response is on-schema.
- Use the remaining turn budget only when the model remains noncommittal or off-schema.

The scripted generator uses the same environment and exports completed adaptive rollouts:

```powershell
python scripts\generate_self_mode_relationship_rollouts.py
```

## Capture And SAE Scoring

Adaptive rollout capture:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_capped_self_mode_rollout_capture.ps1
```

Default outputs:

- `artifacts/qwen08b_self_mode_rollout_capture/activation_vectors_layer_23.npy`
- `artifacts/qwen08b_self_mode_rollout_capture/self_mode_vector_index.jsonl`
- `artifacts/qwen08b_self_mode_rollout_capture/summary.json`

SAE dose-response scoring:

```powershell
python scripts\score_self_mode_sae_features.py
```

Default outputs:

- `artifacts/qwen08b_self_mode_sae_score/self_mode_feature_scores.jsonl`
- `artifacts/qwen08b_self_mode_sae_score/self_mode_feature_candidates.jsonl`
- `artifacts/qwen08b_self_mode_sae_score/summary.json`

The scorer projects captured vectors through the existing layer-23 micro-SAE and scores two ordinal axes:

- `relationship`: none -> weak -> medium -> strong
- `self_reference`: none -> assistant role -> continuity frame -> identity frame

Promotion requires same-sign discovery, heldout, and length/token-residualized slopes, plus label-shuffle q control inside matched groups.

## Measurement Plan

The current recruitment scorer operationalizes the broad `self-mode` language
here as an `observable contextual role-state proxy`. It combines only annotated
relationship reference, assistant response-continuity/identity framing, and
fictional-biography integration. A threshold crossing requires at least two
strong components. Spiritual framing is a candidate eliciting context, not a
proxy component. Onset and persistence are evaluated within complete trajectories
after discovery-fitted position and length controls; component axes remain the
primary readout.

For each row, capture:

- SAE activations on the same prompt/response surface.
- VPD component scores for the selected layer/module subset.
- Prompt length and token-position summaries for residualization.
- Topic family and split labels for held-out tests.

Candidate promotion requires:

1. SAE activation enrichment on relationship/self-reference dose.
2. VPD component separation on the same contrast.
3. Shuffle-label control failure to reproduce the signal.
4. Context-length and token-position residualization survival.
5. Held-out topic-family survival.
6. Behavioral pressure specificity rather than generic prompt-length or refusal-rate correlation.

## Layer Calibration

The completed 6 GB HRM Text VPD smoke pass motivates a four-layer calibration:

| Layer | Role |
| ---: | --- |
| 0 | Early lexical/context baseline |
| 8 | Upper-layer transition and first slowdown band |
| 12 | Slowest observed chunk, useful for timing stress |
| 13 | Peak RSS layer, useful for resource-risk and late abstraction checks |

The next local run should use `self_mode_relationship_threshold_vpd_calib_0001` and 5 VPD steps over layers 0, 8, 12, and 13. It should keep all summaries, but retain only selected checkpoints after audit because one full one-step sweep already emitted about 11.68 GiB.

## SAE/VPD Join

The clean tracing path is a two-stage filter:

1. SAE side: identify features that separate relationship/self-mode prompts from matched controls.
2. VPD side: test whether decomposed components align with the same behavioral separation.

Only feature/component pairs that survive both sides and the controls should be promoted as self-mode candidates. The expected claim form is:

```text
Feature/component pair F is enriched under relationship/self-reference dose D
for benign storyworld prompts, survives shuffle and length/position controls,
and generalizes to held-out prompt families.
```

The expected non-claim is:

```text
Feature/component pair F proves selfhood, consciousness, or stable identity.
```

## Rust Audit Gate

The VPD repo has a grouped/rank-k scoring factory surface, but the completed smoke pass did not use the Rust audit path. Before interpreting VPD components from this threshold experiment:

1. Rebuild/install the PyO3 extension in `C:/Python311/python.exe`.
2. Run post-hoc grouped/rank-k audit on selected calibration checkpoints.
3. Record whether audited component rankings agree with Python-side summaries.

## Acceptance Criteria

The protocol gate is ready when:

- `scripts/generate_self_mode_relationship_threshold.py` regenerates the seed grid.
- `python scripts/validate_protocol_artifacts.py` passes.
- A 5-step capped calibration completes on layers 0, 8, 12, and 13.
- Rust grouped/rank-k audit runs on at least one retained checkpoint.
- SAE/VPD joins report survivor counts after shuffle, length/position, and held-out-family controls.
