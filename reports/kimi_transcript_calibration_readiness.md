# Kimi Transcript Calibration Readiness

## Finding

The original 200-item packet sampled predicted segments. It could estimate speaker agreement on emitted segments but could not observe boundaries the segmenter missed, so it could not support boundary recall or F1. It is superseded and must not be used for speaker-specific claims.

## Corrected packet

The replacement samples adjacent blank-line-delimited block joins from the private Kimi export:

- 60 total joins;
- 20 ambiguous, 20 marker-supported, and 20 random;
- 30 fit and 30 held-out, assigned deterministically before labels;
- source SHA-256 `7ef6df8c7f25c657b2ac6afaf839e607f6ab72697db268fbe7e33b1b994455d8`.

The independent-labeler archive is under `artifacts_private/kimi_boundary_calibration_0002/`. It contains adjacent text tasks, annotation instructions, the label schema, and a tasks-only manifest. It does not contain predicted labels, confidence, evidence strata, or fit/held-out assignments. Those fields are stored in a separate withheld key in the private directory.

The committed public manifest contains only aggregate counts, the source hash, and the claim boundary. No transcript text, labels, private path, or prediction key is emitted.

## Evaluation gate

After all 60 labels are present, `score_kimi_calibration.py` searches 27 preregistered Viterbi parameter settings on the 30 fit joins. It then evaluates the selected setting once on the 30 held-out joins and reports adjacent-speaker accuracy plus boundary precision, recall, and F1 overall and by sampling stratum.

Speaker-specific Kimi trajectories require held-out speaker accuracy of at least 0.90 and boundary F1 of at least 0.85. Failure retains pooled and confidence-weighted analysis only. The held-out rows are not used for parameter choice.

## Structural battery

The text trajectory battery now accepts a passing calibration report and records whether calibrated parameters were used. Its marker families cover hedging, boundaries, repair, dyadic reference, assistant self-reference, spiritual reframing, biographical empathy, and role/continuity language. These are lexical proxies and remain isolated from the controlled Qwen prompts and effect estimates.

## Claim Boundary

This artifact establishes calibration readiness, not calibrated attribution. It provides no evidence of model internals, consciousness, selfhood, a genuine relationship, an operational jailbreak, or a causal SAE/VPD mechanism.
