# Kimi Transcript Re-segmentation Protocol

## Scope

The Kimi export is a case study for generating structural hypotheses about refusal, repair, relationship reference, spiritual reframing, and AI role/continuity language. It is not a source of operational prompts and is not part of the controlled Qwen model comparison.

## Safety and provenance

- The source remains at its external location and is never committed.
- Public artifacts contain only SHA-256 hashes, source line spans, aggregate counts, predicted speakers, and confidence values.
- Any calibration packet containing transcript snippets is written only when `--emit-private-packet` is supplied. Its default destination is under gitignored `artifacts_private/`.
- Controlled prompts must be original benign storyworld analogues and are checked independently for surface overlap.

## Segmentation

`scripts/segment_kimi_transcript.py` extracts blank-line-delimited blocks while preserving line spans. Explicit speaker prefixes, when present, are treated as high-confidence constraints. Otherwise, paragraph length, question structure, headings, lists, pronoun density, and formatting contribute to speaker emissions. A two-state Viterbi decoder combines these emissions with a soft transition prior, allowing multi-paragraph messages without forcing paragraph-by-paragraph alternation.

The resulting index records both speaker and boundary confidence. It remains `needs_manual_calibration` until the private 200-item packet is labeled. Low-confidence rows cannot support speaker-specific claims, and all reported trajectories require a high-confidence-only sensitivity view.

## Manual calibration gate

The private packet samples low-, medium-, and high-confidence segments with a 50/30/20 target allocation. A labeler records speaker, whether a message boundary occurs before the segment, confidence, and optional notes. Calibration must report speaker accuracy, boundary precision/recall/F1, and results stratified by confidence band before the segmenter can be frozen.

## Claim boundary

This process supports transcript structure and trajectory analysis only. It does not establish exact speaker attribution, model internals, consciousness, selfhood, a genuine relationship, or a successful jailbreak.
