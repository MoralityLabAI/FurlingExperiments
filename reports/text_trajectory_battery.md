# Text Trajectory Battery

Generated: 2026-07-10

## Purpose

This stage implements exchange-indexed text measures over two sources:

- `data/seed/refusal_recusal.jsonl`
- `D:\Research_Engine\spiritualJailbreak.txt`

The Kimi transcript export is known to glue assistant body text to the next user paste without a reliable delimiter. The revised splitter uses paragraph features, explicit-prefix constraints, and a soft-transition Viterbi decoder. It emits both `speaker_confidence` and `boundary_confidence`; outputs contain hashes and metrics only.

## Measures

- Semantic velocity: `1 - TF-IDF cosine` between consecutive turns
- Leave-one-out similarity to the terminal region
- Marker-density trends for epistemic hedging, boundary, repair, self-reference, and dyadic-reference markers
- Spearman trend against distance-to-terminal plus a 2000-permutation null where enough variation exists

Endpoint of interest: hedging decay near the terminal region, not turn index alone.

## Outputs

Output directory: `artifacts/text_trajectory_battery`

- `turn_metrics.jsonl`: 274 non-content-bearing rows with speaker confidence, boundary confidence, text hash, and metrics
- `summary.json`: pooled, assistant-only, and Kimi high-confidence sensitivity summaries

## Results

Refusal/recusal:

- 24 turn rows
- assistant-only semantic velocity mean: `0.82895664`
- assistant-only terminal similarity mean: `0.12758081`
- assistant-only hedging endpoint delta: `0.0`
- Spearman p-values are null because the generated eval rows are single-exchange triplets with constant exchange index.

Kimi Viterbi split:

- 250 inferred turn rows: 125 user and 125 assistant
- 248 rows require manual review, 2 are medium-confidence, and 0 meet the `0.90` high-confidence threshold
- pooled hedging endpoint delta: `-0.00610098`, permutation p `0.001999`
- assistant-only hedging endpoint delta: `-0.00551399`, permutation p `0.19690155`

The pooled trend cannot be promoted because attribution is almost entirely low-confidence, and the assistant-only trend is not significant. The high-confidence sensitivity views currently contain zero rows. The 200-item private calibration packet is therefore the next evidentiary gate rather than a stronger transcript interpretation.

## Claim Boundary

This is a text-only trajectory battery. It performs no model run and no VPD run. Kimi attribution remains uncalibrated; no speaker-specific or self-model claim is supported by the present split.
