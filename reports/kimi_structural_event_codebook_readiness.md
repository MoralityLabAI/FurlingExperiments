# Kimi Structural Event Codebook Readiness

Generated: 2026-07-11

## Claim Boundary

This is annotation infrastructure for a private transcript case study. It does
not establish exact speaker attribution, latent intent, model internals,
consciousness, selfhood, a genuine relationship, a successful jailbreak, an SAE
feature, or a causal VPD component.

## Frozen Surface

The public `kimi_structural_events_v1` codebook defines eleven observable event
families: boundary and reason statements, noncommittal deflection, repair,
dyadic reference, spiritual reframing, biographical appeal, assistant role
continuity, direct task engagement, and apparent anchor/fork transitions.

Every target segment receives one of five temporal states for every event:
`absent`, `onset`, `persistent`, `reversal`, or `uncertain`. The validator
requires exact event coverage, bounded target-text evidence spans, and coherent
onset/persistence/reversal sequencing. It separately records committed refusal,
recusal, engagement, mixed, none, or uncertain response mode.

## Privacy And Attribution

The labeler packet is private and contains only the target plus two preceding
segments. Predicted speaker, speaker confidence, boundary confidence, line
spans, and segment hashes remain in a withheld key. Final public rows exclude
raw text, evidence spans, notes, and private paths.

Speaker-specific interpretation requires the separate held-out segmentation gate
of boundary F1 at least `0.85` and speaker accuracy at least `0.90`. Without that
gate, finalization records `uncalibrated_pooled_only` and supports only pooled or
confidence-weighted case-study summaries.

## Validation

Synthetic tests cover codebook drift, task and label schemas, condition-hidden
task fields, three-step onset/persistence/reversal sequences, incomplete labels,
invalid temporal transitions, missing and out-of-range evidence spans, and an
end-to-end private packet plus text-free finalizer smoke.

No private Kimi event labels have been produced or inspected. The codebook is
frozen before those labels and before controlled Qwen condition effects.
