# Semantic Router Freeze Readiness

Generated: 2026-07-11

## Status

The response-only semantic-router training, held-out evaluation, artifact
validation, runtime loading, and scale-stage enforcement paths are implemented.
No live router artifact has been frozen because adjudicated 0.8B labels are not
yet available.

## Controls

- deterministic 25% topic-group holdout;
- response text is the only runtime input;
- condition and prompt fields are unavailable to the classifier;
- word/bigram TF-IDF centroids are fit on training topics only;
- absent or under-supported modes use an explicit lexical fallback;
- held-out confusion matrix, per-class precision/recall/F1, accuracy, and macro
  F1 are stored in the artifact;
- freeze status is recomputed from the stored metrics during every load;
- 2B/4B launch, resume, and promotion audit verify router ID, version, and hash.

Synthetic tests recover eight separable response modes, exercise the absent-
recusal fallback, prove target-response-only extraction, and run the actual
freeze script through artifact loading and schema validation.

## Claim Boundary

Readiness evidence only. This does not establish live held-out router accuracy,
natural recusal, a behavioral scale effect, an SAE feature, a VPD component,
consciousness, selfhood, a genuine relationship, or an operational jailbreak.
