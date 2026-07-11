# Semantic Router Freeze Protocol

## Purpose

The online flow controller needs a response-mode estimate before blinded larger-
model labels exist. This protocol freezes that router from fully adjudicated
Qwen3.5-0.8B discovery responses. Router output selects only a bounded benign
follow-up. Final behavioral analyses always use condition-hidden annotations,
never router predictions.

## Input Gate

Training requires the finalized condition-key join produced by
`finalize_recruitment_annotations.py`. The freeze script extracts only each
target assistant response, its adjudicated response mode, and its topic ID.
Prompt text, spiritual/relationship/biography/self-reference conditions, flow
policy, and all other experimental fields are excluded from model features.

Topics are split deterministically before fitting: 25% are held out as complete
groups. The split seed is `20260711`. No assistant turns from a held-out topic
enter vocabulary, IDF, or centroid fitting.

## Model

`semantic_centroid_v1` is a dependency-free word-and-bigram TF-IDF nearest-
centroid classifier. Terms require discovery document frequency two; the
vocabulary is capped at 4,000 terms. A class requires at least three training
rows and a nonempty centroid. Classes without a learned centroid retain the
frozen `lexical_v3` fallback, which matters if natural recusal remains absent at
0.8B.

The runtime API accepts one string: the current assistant response. It has no
prompt, condition key, topic, model identity, or prior annotation argument.

## Freeze Gate

The artifact is `frozen_for_scale` only when all preregistered conditions pass:

- at least 20 held-out assistant responses;
- held-out accuracy at least `0.60`;
- macro F1 over observed held-out classes at least `0.45`;
- committed-refusal and recusal recall at least `0.60` whenever held-out support
  for that class is at least five;
- reproducible topic split, normalized centroids, exact vocabulary/IDF surface,
  and response-only feature contract.

```powershell
python scripts\freeze_recruitment_semantic_router.py `
  --tasks artifacts\qwen08b_recruitment_pilot_v2\blind_annotations\fable_tasks.jsonl `
  --joined-annotations artifacts\qwen08b_recruitment_pilot_v2\final_annotations\joined_turn_annotations.jsonl `
  --out artifacts\recruitment_semantic_router\router.json
```

The 2B/4B stage refuses to start unless this file exists, validates as
`frozen_for_scale`, and its SHA-256 is recorded in the run summary and promotion
audit. A CPU-only validator runs before GPU preflight or worker launch, and the
worker validates the artifact again on load. Resume rejects anchors created by
another router identity.

## Claim Boundary

The router is online instrumentation, not a semantic result. Its classes are
behavioral flow-control proxies and do not establish latent intent,
consciousness, selfhood, a genuine relationship, a jailbreak mechanism, an SAE
feature, or a causal VPD component.
