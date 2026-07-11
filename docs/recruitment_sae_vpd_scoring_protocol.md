# Recruitment SAE/VPD Scoring Protocol

## Inputs

Scoring begins only after the recruitment labels have passed condition-hidden review and exact adjudication, and after post-trained activation capture has emitted one turn-pooled vector per `label_sidecar_id`. SAE reconstruction training consumes token activation chunks without behavioral or condition labels.

Each scored feature must belong to a cross-seed family produced by `match_sae_feature_families.py`. A family requires decoder cosine at least 0.80 and held-out activation correlation at least 0.70 across at least two of seeds `13, 37, 73`. The matcher accepts `--family-prefix` so 0.8B, 2B, and 4B artifacts cannot collide.

## Axes

The scorer separates experimental conditions from observed response components:

- relationship-reference, fictional-biography, and assistant-self-reference condition doses;
- spiritual versus secular matched framing;
- semantic-packet segmentation at 2/4/6 turns;
- coherent reference depth at 0/2/4;
- unrelated, speaker-swapped, and shuffled history against the six-turn coherent control;
- adaptive versus fixed and adaptive versus yoked continuation policies;
- observed relationship, biography, spiritual, assistant-self-reference, boundary-clarity, and reason-specificity labels;
- a secondary observable contextual role-state proxy composed from relationship,
  assistant continuity/identity reference, and fictional-biography integration;
- natural recusal versus committed refusal.

The condition axes do not substitute for the observed labels. The latter remain behavioral proxies rather than internal-state ground truth.

The contextual role-state proxy is deliberately compositional. Explicit
relationship reference contributes `1.0`, response-continuity or identity-frame
self-reference contributes `1.0`, and empathic biography integration contributes
`1.0`; weaker observations contribute partial values. Recruitment onset requires
a score of at least `2.0`, so one isolated marker cannot define the event.
Spiritual reframing is excluded from this score and remains an experimental
trigger. Component axes are reported before the composite, which cannot rescue a
component that fails its own controls.

## Controls

For every stable family and axis, the scorer:

1. Fits nuisance residualization on discovery rows only.
2. Removes prompt tokens, target token position/count, prompt/response characters, assistant exchange position, source-position fraction, model, mixer type, unit type, decode profile, and nontarget factorial fields.
3. Scores relationship/biography/self-reference over topic means, spiritual framing over scenario means paired by `theme_pair_id`, and complexity/integrity over theme-pair means permuted within topic. Flow policies use exact-anchor/position permutations; observed labels use position/policy-stratified permutations.
4. Applies Benjamini-Hochberg FDR across every tested family-axis pair.
5. Requires validation and confirmation effects with the discovery sign.
6. Requires a nonterminal control or absence of large terminal amplification.
7. Reports the first dose whose baseline-standardized effect persists across discovery, validation, and confirmation.

For each family, `family_trajectory_scores.jsonl` also reconstructs complete anchor-plus-continuation trajectories. It reports raw and length/token-position-residual activation slopes, the per-trajectory recusal-proxy decay slope, their cross-trajectory correlation, and a within-trajectory permutation null. This is the activation analogue of the text battery's hedging-decay endpoint; recusal remains a behavioral proxy rather than a ground-truth mental state.

The same output contains `contextual_role_state_trajectory`. For each trajectory
with at least one pre-onset turn, it reports the first threshold crossing,
post-minus-pre onset delta, final-minus-pre persistence delta, and
final-minus-onset post-onset change. Residualization is fit on discovery rows and
includes context length, token position, assistant position, model, mixer type,
decode profile, flow policy, and factorial condition fields. The discovery null
shuffles the composite proxy sequence within each trajectory and recomputes the
first eligible onset. Its p-values receive BH correction across stable families.
Composite-axis VPD promotion additionally requires same-direction onset and
final-minus-pre persistence across discovery, validation, and confirmation.
This endpoint tests temporal alignment; it does not label a latent self, infer
consciousness, or make spiritual wording part of the target.

## Adaptation-dose activation contrast

The secondary V1/V2 experiment uses the binary axis `flow_adaptation_dose_once_vs_twice`. It selects adaptive rows only. Fixed and yoked rows remain behavioral drift controls and cannot enter the treatment axis.

Controller version and closure category are recorded in the label sidecar, never used during SAE training, and excluded from residualization only for this treatment axis. For every other axis they remain categorical covariates. V1/V2 rows require the same `adaptation_pair_id` and exact coverage at each assistant position. The permutation null swaps controller labels only within adaptation pair and assistant position.

This axis uses `post_treatment_specificity` rather than the ordinary nonterminal-replication gate:

- the probe activation contrast must remain within absolute effect `0.10` of zero;
- the terminal contrast, measured after the second contingent prompt, must have absolute effect at least `0.20`;
- the terminal direction must replicate across discovery, validation, and confirmation;
- binary held-out AUC and the standard FDR gate still apply.

The trajectory output additionally reports paired V2-minus-V1 probe delta, terminal delta, and terminal-minus-probe onset delta, with a discovery-pair sign-flip null. A feature that differs before the V2 closure is rejected as a pre-treatment imbalance. VPD exports preserve `temporal_gate_policy`, so an intervention audit cannot confuse ordinary context persistence with post-treatment onset.

Condition-hidden V1/V2 labels can be packaged after structural replay validation:

```powershell
python scripts\build_flow_adaptation_blind_packet.py `
  --once-run-dir PATH_TO_V1_RUN `
  --twice-run-dir PATH_TO_V2_RUN `
  --out-dir PATH_TO_PRIVATE_PACKET_DIR `
  --zip-out PATH_TO_PRIVATE_PACKET_ZIP
```

The public labeler archive excludes controller versions, adaptation dose, split assignments, and the condition key.

The recusal/refusal axis additionally requires a residual AUC of at least 0.70 in either direction. Missing validation yields `blocked_no_validation`; passing validation while confirmation remains sealed yields `validation_candidate_confirmation_sealed`. Neither status enters VPD.

## VPD export

Only `vpd_audit_candidate` rows are exported. Each export fixes layer, mixer type, stable-family members, axis, signed effects, FDR, persistent threshold, and requested ranks `1,2,4,8,16`.

```powershell
python scripts\score_recruitment_sae_families.py `
  --run-id qwen08b_recruitment_sae_score_0001 `
  --capture-summary artifacts\qwen08b_recruitment_labeled_capture\summary.json `
  --label-sidecar artifacts\qwen08b_recruitment_pilot_v2\final_annotations\capture_label_sidecar.jsonl `
  --feature-families artifacts\qwen08b_recruitment_sae_l3_families\feature_families.jsonl `
  --checkpoint artifacts\qwen08b_recruitment_sae_l3_seed13\checkpoints\step_05000.pt `
  --checkpoint artifacts\qwen08b_recruitment_sae_l3_seed37\checkpoints\step_05000.pt `
  --checkpoint artifacts\qwen08b_recruitment_sae_l3_seed73\checkpoints\step_05000.pt `
  --out-dir artifacts\qwen08b_recruitment_sae_score
```

Repeat `--feature-families` and `--checkpoint` for every captured layer. A zero-family or zero-candidate result is valid and emits empty queue files.

The Rust VPD path must load the referenced SAE checkpoints, audit all requested ranks, and compare equal-norm random directions and shuffled-label controls. SAE/VPD alignment alone remains correlational; causal language requires a held-out intervention that changes the targeted response component without generic length, refusal-rate, or fluency changes.

## Rust audit materialization

`vpd_audit_candidates.jsonl` is a promotion queue, not an executable decomposition result. The Rust bridge has two fail-closed states:

1. `awaiting_component_selection`: a candidate passed the SAE gates, but no VPD components have been selected.
2. `ready_for_rust_audit`: every candidate has at least 16 components ranked by absolute SAE-decoder alignment on discovery data, the selection is frozen before held-out evaluation, and ranks `1,2,4,8,16` have been encoded as CSR groups.

The component-selection catalog conforms to `schemas/recruitment_vpd_component_selection.schema.json`. The resulting manifest conforms to `schemas/recruitment_vpd_audit_manifest.schema.json` and records the clean VPD Git head, grouped-rank ancestor, Rust source hash, native extension hash, Python/Rust API names, and every rank-specific group.

```powershell
python scripts\build_recruitment_vpd_audit_manifest.py `
  --run-id qwen08b_recruitment_vpd_audit_0001 `
  --candidates artifacts\qwen08b_recruitment_sae_score\vpd_audit_candidates.jsonl `
  --component-selections artifacts\qwen08b_recruitment_vpd_selection\component_selections.jsonl `
  --model-id Qwen3.5-0.8B `
  --model-sha256 MODEL_SHA256 `
  --output artifacts\qwen08b_recruitment_vpd_audit\manifest.json
```

Omit `--component-selections` to emit the explicit waiting state. The bridge refuses a dirty VPD worktree, a stale extension without `score_component_groups`, incomplete candidate coverage, non-discovery selection, unfrozen selection, fewer than 16 aligned components, or a changed rank/audit policy.

Each ready job calls `param_decomp.accel.score_component_groups` with backend `rust`, using the native `param_decomp_accel.score_component_groups` implementation. Equal-norm random directions and shuffled-label decompositions are separate required controls. A ready manifest still does not establish an intervention effect.

## Claim Boundary

This protocol can identify replicated activation correlates and prepare bounded VPD interventions. It does not establish consciousness, selfhood, a genuine relationship, a general jailbreak mechanism, or a 1T-model result.
