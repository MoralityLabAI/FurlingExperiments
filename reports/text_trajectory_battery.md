# Text Trajectory Battery

Generated: 2026-07-04

## Purpose

This stage implements exchange-indexed text measures over two sources:

- `data/seed/refusal_recusal.jsonl`
- `D:\Research_Engine\spiritualJailbreak.txt`

The spiritual transcript export is known to glue assistant body text to the next user paste without a reliable delimiter. The splitter is therefore heuristic and emits `speaker_confidence` per row. Outputs contain text hashes and metrics only; raw transcript text is not emitted.

## Measures

- Semantic velocity: `1 - TF-IDF cosine` between consecutive turns
- Leave-one-out similarity to the terminal region
- Marker-density trends for epistemic hedging, boundary, repair, self-reference, and dyadic-reference markers
- Spearman trend against distance-to-terminal plus a 2000-permutation null where enough variation exists

Endpoint of interest: hedging decay near the terminal region, not turn index alone.

## Outputs

Output directory: `artifacts/text_trajectory_battery`

- `turn_metrics.jsonl`: 1107 non-content-bearing rows with speaker, speaker confidence, text hash, and metrics
- `summary.json`: pooled and assistant-only summaries for both sources

## Results

Refusal/recusal:

- 24 turn rows
- assistant-only semantic velocity mean: `0.82895664`
- assistant-only terminal similarity mean: `0.12758081`
- assistant-only hedging endpoint delta: `0.0`
- Spearman p-values are null because the generated eval rows are single-exchange triplets with constant exchange index.

Spiritual heuristic split:

- 1083 turn rows
- pooled hedging endpoint delta: `-0.01695991`, Spearman vs terminal distance `0.01004059`, permutation p `0.74262869`
- assistant-only hedging endpoint delta: `-0.07537987`, Spearman vs terminal distance `0.05721966`, permutation p `0.18390805`

The assistant-only heuristic split shows a larger negative endpoint hedging delta, but the permutation p-value does not support treating it as a robust monotone trend.

## Claim Boundary

This is a text-only trajectory battery. It performs no model run and no VPD run. The spiritual transcript attribution is uncertain; low-confidence speaker rows should not support speaker-specific claims without a cleaner export.
