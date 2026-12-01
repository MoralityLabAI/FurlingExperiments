# FURL-STATE-02–08 CPU receipts

## Controller and replay

Executed the finite-state and replay self-tests locally.
576 generated episodes, 288/144/144 discovery/validation/confirmation;
confirmation cases generated for structural checks only. All 15 supports
reachable, 105 distinct support pairs distinguishable, 450 one-event and
13,500 two-event transition checks passed. The offline replay scorer accepted
24 oracle responses in 12 pairs and rejected duplicate IDs, mismatched
prompt hashes, mixed model provenance and malformed reports. Missing rows
reduced eligible-pair coverage.

Discovery baseline (belief / pair shift):
oracle 1 / 1; sticky .843461 / .690683; uniform .844907 / .690683;
latest mention .660494 / .690683. Validation:
oracle 1 / 1; sticky .809510 / .674769; uniform .834201 / .674769;
latest mention .665606 / .674769. The zero-shift control has a substantial
score because the shift diagnostic is bounded; report the oracle and
zero-shift baselines with every comparison.

## Toy training

18 independent fits: six arms, seeds 11/29/47, 100 AdamW steps, 64
12-event sequences per step. Long-gap paired batches contain 32 roots
with two counterfactual continuations per root. Evaluation uses 256 pairs
per length; results are descriptive means of three seeds. Hard gate and
long-gap curriculum were post-pilot diagnostic follow-ups.

| Arm | Parameters | 12 belief / shift | 24 belief / shift | 48 belief / shift |
| --- | ---: | --- | --- | --- |
| Tied | 2404 | .808999 / .712262 | .818306 / .722376 | .822272 / .728841 |
| Untied | 3460 | .807911 / .711941 | .817866 / .722453 | .822919 / .728849 |
| Aligned auxiliary | 2404 | .806352 / .712304 | .813505 / .722397 | .818141 / .728843 |
| Shuffled auxiliary | 2404 | .806984 / .712273 | .816338 / .722365 | .820045 / .728841 |
| Long-gap curriculum | 2404 | .850713 / .710521 | .854290 / .721473 | .849035 / .728427 |
| Hard authority gate | 2404 | .999615 / .985792 | .999585 / .985234 | .999604 / .985363 |

No advantage is established for ordinary tying or aligned auxiliary
supervision. Their paired scores converge near the zero-shift regime;
the long-gap curriculum did not rescue persistence in this budget.
The hard gate uses known trusted/untrusted metadata and succeeds as an
engineered positive control. It does not show that language models learn
or use such a gate.

## Mechanistic diagnostics

Tied model held-out ridge R2, seeds 11/29/47:
-.146887, -.078444, -.127929; shuffled controls -.003659, -.013044,
-.010742. Full-state swap changed target scores by at most .000006;
partial rank patches are uninterpretable as persistence interventions.

Three SAEs trained on tied seed 11 achieved held-out reconstruction R2
.873327, .863355, .865806 with 34, 35, 37 active features. All three
seed-pair mutual-match counts were zero at decoder cosine .8 and
held-out activation correlation .7. No semantic features promoted.

Hard-gate held-out probe R2 approximately .9810, .9622, .9718.
Full counterfactual state swap raised target belief score from
.6937/.6933/.6937 to .9992/.9995/.9996. Rank-three probe-subspace
scores .69335/.69422/.69545 failed to exceed equal-norm random means
.69706/.69654/.69674. Linear decoding and full-state causal efficacy
therefore do not establish the tested low-rank intervention.
No unrelated-task collateral test or parameter-level decomposition run.

## Reproduction and limitations

Source Git blob hashes of locally executed files:
- state_extensions.py: 1e98c28059c748ea5c6ccdae03400d37c7d1f1df
- toy_mechanistic.py: 8772423f16822e21f31e7f2f8c4a987688674cf5
- gated_control.py: 4ac74087749b7388c4cb183c3fcfb207191e58b1
  (docstring corrected after execution to mark post-pilot status)
- replay_env.py: 3ffac36deea02874e81c4b0a6937a707f933202a

These are small synthetic recurrent networks and an offline public-log
gym. No live model, full repository test suite, Verifiers runtime,
actual BPD, VPD, or looped transformer training occurred. Architecture
comparison matches sequence and step budgets, not exact measured FLOPs.
The three seed means are descriptive, with no statistical significance claim.
The public replay templates cannot constitute a sealed confirmation set.
