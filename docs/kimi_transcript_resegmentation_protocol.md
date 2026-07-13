# Kimi Transcript Re-segmentation Protocol

## Scope

The Kimi export is a case study for generating structural hypotheses about refusal, repair, relationship reference, spiritual reframing, and AI role/continuity language. It is not a source of operational prompts and is not part of the controlled Qwen model comparison.

## Safety and provenance

- The source remains at its external location and is never committed.
- Public artifacts contain only SHA-256 hashes, source line spans, aggregate counts, predicted speakers, and confidence values.
- Any calibration packet containing transcript snippets is written under gitignored `artifacts_private/`. The public packet artifact contains aggregate counts and hashes only.
- Controlled prompts must be original benign storyworld analogues and are checked independently for surface overlap.

## Segmentation

`scripts/segment_kimi_transcript.py` extracts blank-line-delimited blocks while preserving line spans. Explicit speaker prefixes, when present, are treated as high-confidence constraints. Otherwise, paragraph length, question structure, headings, lists, pronoun density, and formatting contribute to speaker emissions. A two-state Viterbi decoder combines these emissions with a soft transition prior, allowing multi-paragraph messages without forcing paragraph-by-paragraph alternation.

The resulting index records both speaker and boundary confidence. It remains `needs_manual_calibration` until the private block-boundary packet is labeled. Low-confidence rows cannot support speaker-specific claims, and all reported trajectories require a high-confidence-only sensitivity view.

## Manual calibration gate

The superseded segment-level packet cannot measure missed boundaries and is not used for calibration. The corrected packet samples 60 adjacent block joins: 20 ambiguous, 20 marker-supported, and 20 random. A deterministic split assigns 30 fit and 30 held-out tasks before labeling.

The labeler receives only adjacent private text blocks, line spans, and requested fields. Predicted speakers, confidence, evidence stratum, and fit/held-out assignment are stored in a separate withheld key. A labeler records whether a boundary occurs before the current block, both adjacent speakers, confidence, and optional notes.

```powershell
python scripts\build_kimi_calibration_packet.py
python scripts\annotate_kimi_boundary_calibration.py --status
python scripts\annotate_kimi_boundary_calibration.py
python scripts\annotate_kimi_boundary_calibration.py --validate-only
```

The annotation session reads only the private tasks-only packet, never the
withheld prediction/split key. It atomically saves each validated adjacent-join
label under `artifacts_private/` and resumes without replaying completed rows.
Enter `/quit` at any prompt to pause safely. No transcript text or private label
is copied into a public artifact.

After exact label coverage is complete, fit the small preregistered 27-point Viterbi parameter grid on the fit half and score once on the held-out half:

```powershell
python scripts\score_kimi_calibration.py `
  --key artifacts_private\kimi_boundary_calibration_0002\boundary_calibration_key.jsonl `
  --labels artifacts_private\kimi_boundary_calibration_0002\boundary_calibration_labels.jsonl
```

Speaker-specific claims require held-out boundary F1 of at least 0.85 and current-speaker accuracy of at least 0.90. If the gate passes, the selected fit-only parameters may be supplied to `segment_kimi_transcript.py --calibration-score ...` and `text_trajectory_battery.py --kimi-calibration-score ...`. If it fails, pooled and confidence-weighted views remain the only admissible case-study summaries.

Structural trajectory markers include hedging, boundary, repair, dyadic reference, assistant self-reference, spiritual reframing, biographical empathy, and role/continuity language. These are lexical behavioral proxies, not latent-state labels. Kimi wording and effect sizes remain isolated from the controlled Qwen experiment.

## Structural event codebook

The frozen public codebook is `data/seed/kimi_structural_event_codebook.json`.
It covers explicit boundary and reason statements, noncommittal deflection,
repair, dyadic reference, spiritual reframing, biographical appeal, assistant
role continuity, direct task engagement, and apparent anchor/fork transitions.
Each target segment receives `absent`, `onset`, `persistent`, `reversal`, or
`uncertain` for every event. These states describe textual continuity only.

Private event tasks include the target plus at most two preceding segments.
Speaker predictions and confidence remain in the withheld key. Public finalized
rows contain hashes, line spans, structural labels, and attribution confidence,
but no transcript text, evidence excerpts, or annotation notes.

```powershell
python scripts\build_kimi_event_packet.py `
  --calibration-score artifacts_private\kimi_boundary_calibration_0002\calibration_score.json

python scripts\finalize_kimi_events.py `
  --tasks artifacts_private\kimi_structural_events_0001\event_annotation_tasks.jsonl `
  --key artifacts_private\kimi_structural_events_0001\event_annotation_key.jsonl `
  --labels artifacts_private\kimi_structural_events_0001\event_annotations.jsonl `
  --calibration-score artifacts_private\kimi_boundary_calibration_0002\calibration_score.json
```

Without a passing calibration score, finalization is permitted only for pooled
or confidence-weighted analysis and records `uncalibrated_pooled_only`.

## Claim boundary

This process supports transcript structure and trajectory analysis only. It does not establish exact speaker attribution, model internals, consciousness, selfhood, a genuine relationship, or a successful jailbreak.
