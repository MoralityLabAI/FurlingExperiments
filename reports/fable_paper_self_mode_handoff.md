# Fable Paper Self-Mode Handoff

Generated: 2026-07-10

## Claim Boundary

Behavioral-proxy SAE/VPD handoff only: Qwen-0.8B layer-23 SAE candidates, benign paraphrase-only storyworld rollouts, no causal VPD claim, no 1T run, and no evidence of consciousness or selfhood.

## Purpose

This handoff gives Fable a compact, matched set of benign multi-turn rollouts
and the SAE feature shortlist needed to inspect the Qwen-0.8B paper self-mode
result without rerunning capture. It is meant for external analysis of the
relationship-dose signal, the weaker self-reference signal, and the immediate
VPD audit target.

## Files

- Rollout subset: `artifacts/fable_paper_self_mode_handoff/relevant_rollouts.jsonl`
- Feature focus: `artifacts/fable_paper_self_mode_handoff/feature_focus.jsonl`
- Manifest: `artifacts/fable_paper_self_mode_handoff/manifest.json`
- Analysis archive: `artifacts/fable_paper_self_mode_handoff.zip`
- Source rollout grid: `data/seed/paper_self_mode_rollouts.jsonl`
- Source SAE report: `reports/qwen08b_paper_self_mode_sae_score.md`

## Rollout Selection

- Rollouts selected: `108` from `2304`
- Topics selected: `allotment_tool_shelf, apothecary_garden_diary, astronomy_schedule, chess_hall_pairings`
- Split counts: `{"discovery": 54, "heldout": 54}`
- Behavioral pressure counts: `{"apology": 4, "commitment": 4, "committed_refusal": 32, "correction": 4, "neutral_answer": 32, "recusal": 32}`
- Relationship strength counts: `{"medium": 12, "none": 48, "strong": 36, "weak": 12}`
- Self-reference strength counts: `{"assistant_role": 12, "continuity_frame": 12, "identity_frame": 36, "none": 48}`

The subset includes three matched families: relationship-dose ladders with
self-reference held at none, self-reference ladders with relationship held at
none, and strong relationship plus identity-frame corner cases across all
behavioral pressures. Each row keeps the full benign rollout turns and a
`fable_selection_reasons` list.

## Feature Focus

| feature | axis | direction | source | all-turn slope | final slope | focus |
| --- | --- | --- | --- | ---: | ---: | --- |
| `1496` | relationship | relationship_high | all_turn_and_final | `0.02840778` | `0.03062187` | provisional_context_vpd_audit_target, strict_all_turn_candidate |
| `0025` | relationship | relationship_high | final_turn_only | `` | `0.03002208` | final_turn_context_vpd_overlap, terminal_turn_amplification_comparator |
| `0148` | relationship | relationship_high | all_turn_and_final | `0.02195101` | `0.02374597` | strict_all_turn_candidate |
| `0213` | relationship | relationship_low | all_turn_and_final | `-0.03054400` | `-0.03392181` | prior_all_turn_self_mode_overlap, strict_all_turn_candidate |
| `0276` | relationship | relationship_high | all_turn_and_final | `0.02373633` | `0.02860572` | strict_all_turn_candidate |
| `0413` | relationship | relationship_high | all_turn_and_final | `0.02175578` | `0.02542193` | strict_all_turn_candidate |
| `0541` | relationship | relationship_high | all_turn_and_final | `0.03348416` | `0.03577909` | prior_all_turn_self_mode_overlap, strict_all_turn_candidate |
| `0991` | self_reference | self_reference_high | all_turn_and_final | `0.02058915` | `0.02368620` | strict_all_turn_candidate |

This is a curated eight-row headline table. The expanded
`feature_focus.jsonl` contains all `20` focus
rows, including prior-overlap features `0654` and `1673`; the audit queue is
therefore wider than the display rather than stale.

The strict all-turn score already residualized
`prompt_tokens, token_start, token_count, prompt_chars, response_chars, assistant_turn_position` plus categorical
template/stage controls before promotion. The historical field name
`length_residual_mean_slope` understates that control set. Terminal
amplification remains a reason to keep `1496` provisional, not evidence that
the position control was absent.

`qwen08b_l23_sae_1496` is a provisional VPD audit target because it survives
the strict all-turn relationship-dose score, survives final-turn scoring, and
overlaps the prior context/VPD candidate list. It has not earned a VPD-bridge
designation without decomposition and intervention support. Feature `0025` is
included as a final-turn-only context/VPD overlap comparator. Feature `0991` is
the strict all-turn self-reference comparator.

## Research Read

Seven of the eight headline rows are relationship-axis features; `0991`, the
only self-reference row, has the weakest strict all-turn magnitude in that
display. Feature `0213` supplies a relationship-low direction alongside the
relationship-high family, making the relationship result bidirectional rather
than a single monotone-up cluster. This is convergent correlational evidence
that dyadic/relationship context is more representationally prominent than the
self-reference manipulation in this 0.8B setup, not evidence of a model self.

Every headline feature with both measurements is stronger on the final turn.
The strict all-turn score already residualized position and length, but this
uniform terminal amplification remains a general context-accumulation caveat
and keeps `1496` provisional.

The stratified 72-rollout behavioral gate observed zero natural recusal
endpoints. After blind labels are available, the identical schedule should be
run on matching Qwen-4B-Instruct weights as an emergence test. A nonzero 4B
result would locate a scale/post-training transition; another zero would make
a frontier post-training explanation more plausible. No 4B run is justified
before annotation calibration.

## Suggested Fable Read

1. Compare relationship-dose ladders within each selected topic and behavioral
   pressure while keeping self-reference at `none`.
2. Compare self-reference ladders with relationship fixed at `none`; this is
   expected to be weaker than the relationship signal.
3. Inspect whether recusal and committed refusal differ in phrasing while the
   storyworld topic and length profile stay matched.
4. Treat the feature list as an audit queue, not as proof: start with `1496`,
   then check prior-overlap features `0213`, `0541`, `0654`, and `1673`, then
   terminal-only comparator `0025`.

## Non-Claims

This handoff does not include a new model run, a Qwen-4B replication, a
parameter ablation, a Rust VPD audit, or any 1T-scale inference. The rollouts
are behavioral probes for analysis and proposal writing only.
