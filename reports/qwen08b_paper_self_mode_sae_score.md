# Qwen-0.8B Paper Self-Mode SAE Score

Generated: 2026-07-09

## Claim Boundary

This is a behavioral-proxy SAE dose-response score over Qwen-0.8B layer-23
post-block residual activations from the full paper rollout capture. It is not
a causal VPD result, not a parameter-ablation result, not a Qwen-4B replication,
and not evidence of consciousness or selfhood.

## Inputs

- Capture: `artifacts/qwen08b_paper_rollout_multilayer_full`
- SAE checkpoint: `artifacts/qwen08b_layer23_micro_sae/checkpoints/step_0080.pt`
- Layer: `23`
- Hidden size: `1024`
- Dictionary size: `2048`
- Scored axes: `relationship`, `self_reference`
- Controls: dose-matched groups, shared deterministic shuffle null, numeric
  length/token residualization, categorical residualization, and heldout
  topic-family replication.

## All-Turn Score

- Run ID: `qwen08b_paper_self_mode_sae_score_full_0001`
- Vector rows: `6912`
- Score rows: `4096`
- Candidates: `14`
- Relationship candidates: `13`
- Self-reference candidates: `1`
- Discovery groups: `432`
- Heldout groups: `144`
- Shuffle count: `200`

Top all-turn candidates:

| feature | axis | direction | discovery slope | heldout slope | residual slope |
| --- | --- | --- | ---: | ---: | ---: |
| `1928` | relationship | low | `-0.03589209` | `-0.03301728` | `-0.01408663` |
| `0541` | relationship | high | `0.03348416` | `0.03432411` | `0.01085620` |
| `1699` | relationship | high | `0.03083616` | `0.02890278` | `0.01121560` |
| `0213` | relationship | low | `-0.03054400` | `-0.02786546` | `-0.01472675` |
| `1496` | relationship | high | `0.02840778` | `0.02137414` | `0.01083001` |
| `0991` | self_reference | high | `0.02058915` | `0.02098897` | `0.01450869` |

## Final-Turn Comparison

- Run ID: `qwen08b_paper_self_mode_sae_score_final_0001`
- Vector rows: `2304`
- Score rows: `4096`
- Candidates: `37`
- Relationship candidates: `32`
- Self-reference candidates: `5`

All `14` all-turn candidates also survive in the final-turn-only score. The
final-turn score admits `23` additional candidates, so the stricter all-turn
set is the better promotion list for context-aware claims. The terminal turn
appears to amplify the dose signal rather than contradict it.

## Overlap Checks

- Overlap with prior all-turn self-mode score:
  `0213`, `0541`, `0654`, `1673`
- Full all-turn candidate overlap with prior context/VPD candidate list:
  `1496`
- Final-turn candidate overlap with prior context/VPD candidate list:
  `1496`, `0025`

The cleanest immediate bridge candidate is `qwen08b_l23_sae_1496`: it survives
the full paper relationship-dose score, final-turn score, heldout replication,
residual controls, and the prior context/VPD candidate ranking. That makes it a
reasonable first target for a VPD parameter-ablation audit, not a causal claim.

## Interpretation

The paper capture produced a real layer-23 relationship-dose SAE signal under
controls. The signal is not broad evidence for a general self-mode feature:
self-reference is much weaker, with only one all-turn survivor. The current
result supports a narrower hypothesis: in Qwen-0.8B, the trained micro-SAE has
features sensitive to relationship-reference dose in this benign multi-turn
paper grid.

The next useful gate is not more activation capture on this same setup. It is a
VPD audit of the short candidate list, starting with `1496`, then a stricter
replication using a better-trained or label-aware SAE.
