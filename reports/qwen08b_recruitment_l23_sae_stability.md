# Qwen 0.8B Recruitment SAE Stability And Proxy Score

Generated: 2026-07-13

## Question

Does the complete condition-hidden Qwen3.5-0.8B Q4_K_M residual corpus support reproducible layer-23 SAE families, and do any of those families survive the existing controls for observed relationship reference, assistant self-reference, contextual role state, or refusal/recusal mode?

The reconstruction answer is yes: 13 step-1,000 feature families recur across at least two of three seeds, five recur across all three seeds, and 11 remain at least two-thirds aligned through steps 2,500 and 5,000. The semantic answer is no: no family passes the complete proxy-label, residual, permutation, held-out, temporal, and trajectory gate.

## Frozen Inputs

- Residual corpus: `artifacts/qwen08b_recruitment_blind_capture_gguf_rows000_252_v2/summary.json`
- Layer: 23, a full-attention block
- Training rows: 10,550 target-assistant token residuals of width 1024
- SAE: expansion 4, dictionary 4096, top-k 32, learning rate 0.0003
- Seeds: 13, 37, and 73
- Split: 80 training and 16 validation `blind_id` groups, fixed by split seed 1729
- Split overlap: zero for every checkpoint
- Primary comparison horizon: step 1,000, selected from label-free reconstruction diagnostics before semantic scoring
- Sensitivity horizon: step 5,000, applied only to the fixed 13-family step-1,000 set
- Weight backend: Q4_K_M GGUF proxy, not a full-precision checkpoint-family replication

Behavioral labels and the sealed condition key were not read during residual capture, split construction, SAE optimization, or cross-seed matching.

## Training Results

| Seed | Step-1,000 EV | Step-1,000 MSE | Step-1,000 dead | Step-5,000 EV | Step-5,000 MSE | Step-5,000 dead | Peak process commit |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 13 | 0.88660 | 0.11408 | 0.48193 | 0.91896 | 0.08152 | 0.49805 | 2,009.391 MB |
| 37 | 0.88620 | 0.11448 | 0.49219 | 0.91846 | 0.08203 | 0.51099 | 2,010.562 MB |
| 73 | 0.88697 | 0.11370 | 0.48071 | 0.91914 | 0.08134 | 0.50610 | 2,008.609 MB |

Every run completed 5,000 steps under the 2,048 MB per-process Job Object limit and passed owned-PID cleanup. Seeds 37 and 73 each took about 279 seconds. Seed 13 took 1,173.762 seconds because an earlier failed seed-37 attempt overlapped it; that runtime is not a throughput estimate, but its checkpoints and metrics completed normally.

About half the 4,096-feature dictionary is dead at every selected horizon. These are useful sparse reconstruction dictionaries, not converged or exhaustive feature maps.

## Cross-Seed Stability

Matching requires mutual decoder nearest neighbors with cosine at least 0.80 and held-out activation correlation at least 0.70. All checkpoints must share layer, horizon, dictionary, top-k, training groups, validation groups, and split seed. Transitive components containing two features from one seed are rejected.

| Step | Pair matches | Stable families | Three-seed | Two-seed | Ambiguous components |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 0 | 0 | 0 | 0 | 0 |
| 500 | 6 | 3 | 2 | 1 | 0 |
| 1,000 | 21 | 13 | 5 | 8 | 0 |
| 2,500 | 43 | 25 | 11 | 14 | 0 |
| 5,000 | 47 | 27 | 12 | 15 | 0 |

For the fixed step-1,000 set, 11 of 13 families retain best-member Jaccard at least two-thirds at both later horizons; eight remain exact families at steps 1,000, 2,500, and 5,000. Seventeen pairwise feature matches are present at the anchor and both later horizons. The zero-family step-100 result is a useful undertraining control.

Artifacts:

- Primary families: `artifacts/qwen08b_recruitment_l23_sae_stability_step1000/feature_families.jsonl`
- Horizon analysis: `artifacts/qwen08b_recruitment_l23_sae_horizon_analysis/summary.json`
- Anchor trajectories: `artifacts/qwen08b_recruitment_l23_sae_horizon_analysis/anchor_family_trajectories.jsonl`
- External checkpoint hashes and compact primary-horizon receipts: `artifacts/qwen08b_recruitment_l23_sae_primary_proxy_step1000_0001/manifest.json`

## Promotion-Blocked Proxy Score

The exploratory sidecar joins the 252 condition-hidden primary-model annotations to captured rows by exact `label_sidecar_id`. It does not read the condition key and therefore cannot score randomized relationship, biography, spiritual-theme, context-complexity, or flow assignments. It can score only observed annotation axes. Task-level hash splits produce 152 discovery, 52 validation, and 48 confirmation rows.

Primary-model response-mode counts are 197 engagement, 39 committed refusal, 13 recusal, and 3 off-schema. Recusal is especially sparse across discovery/validation/confirmation: 5/6/2. These are model-generated behavioral proxies, not human ground truth.

The step-1,000 score evaluated 13 families over 20 axes with 2,000 grouped permutations, numeric length/position residualization, categorical residualization, held-out task groups, terminal amplification controls, and contextual-role trajectory controls. All 260 rows were sealed as `exploratory_primary_proxy_only`; validation and VPD exports are empty.

Two near-misses define the next replication targets:

| Family / axis | Discovery | Validation | Confirmation | Control result |
| --- | ---: | ---: | ---: | --- |
| family 0002 / observed relationship | -0.158 | -0.206 | -0.217 | three-seed and horizon-persistent; step-1,000 `q=0.130`, below effect threshold |
| family 0009 / recusal vs refusal | -0.215 | -0.458 | -0.827 | same sign, but `q=0.760` and 7.83x terminal amplification |

Family 0013 showed a large positive recusal/refusal effect in discovery (`0.674`, AUC `0.945`) and a smaller positive validation effect (`0.357`, AUC `0.700`), then reversed in confirmation (`-0.059`, two recusal rows). Its global `q` was `0.295`; it is not a candidate.

At the step-5,000 sensitivity horizon, fixed family 0002 remained relationship-low (`-0.154/-0.198/-0.245`) and reached `q=0.065`, but still missed the preregistered discovery-effect threshold of 0.20. Its contextual-role-state composite failed the onset/trajectory gate. This sensitivity result does not replace the step-1,000 primary result.

No stable family passed as an observed assistant-self-reference, contextual-role-state, spiritual-reframing, or refusal/recusal feature. No VPD decomposition is authorized from this score.

## Next Gate

1. Complete independent human labeling and adjudication without exposing annotators to the condition key. The current 20-task/50-turn packet is a calibration floor; the 13 proxy recusal rows need targeted blind review because confirmation currently contains only two.
2. Freeze a human-calibrated sidecar, then rerun the exact step-1,000 score. Keep family 0002 and family 0009 named as replication targets, not selected positives.
3. Unblind randomized conditions only after human calibration to test relationship dose, biography dose, spiritual-theme pairs, context integrity, and adaptive-flow effects.
4. Replicate the identical schedule on Qwen 4B with model-appropriate layer sites and block-type metadata. Compare behavior first; train SAEs only if response-mode support and resource preflight pass.
5. Send only a human-calibrated, held-out survivor to the rank-k Rust VPD audit and equal-norm intervention controls.

## Claim Boundary

- This is a Q4_K_M Qwen3.5-0.8B proxy, not full-precision Qwen and not a 1T run.
- The SAE dictionaries still have roughly 48-51% dead features and are not exhaustive.
- Cross-seed stability establishes reproducible reconstruction directions, not semantics.
- Primary-model annotations are uncalibrated behavioral proxies; the condition key remained sealed in the reported score.
- The apparent relationship-low direction misses the primary thresholds and is only a replication target.
- Recusal has 13 proxy examples and only two in confirmation; no refusal/recusal feature is established.
- No feature passed the complete gate, no VPD candidate was exported, and no causal intervention was run.
- Nothing here establishes a self-model, identity state, consciousness, a genuine relationship, or an operational jailbreak mechanism.
