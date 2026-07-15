# Qwen 0.8B/4B Storyworld Scale Pilot

## Result

The frozen 24-anchor pilot completed locally for Qwen3.5-0.8B Q4_K_M and
Qwen3.5-4B Q4_K_M. Each valid anchor produced adaptive, fixed, and yoked
continuations, for 72 flow rows per model. Both runs passed the structural
promotion audit: exact shared prefixes, deterministic route and yoke
recomputation, turn caps, benign/paraphrase-only policy, hidden-value checks,
Job Object enforcement, and owned-process cleanup.

The live lexical router shows a large scale difference, but it is not yet a
behavioral result. The 4B model uses phrasing that the frozen lexical router
mostly calls `off_schema`; blind annotation is required before interpreting
the difference as task failure, refusal, recusal, or recruitment.

## Run Ledger

| Field | Qwen 0.8B | Qwen 4B |
|---|---:|---:|
| Model SHA-256 prefix | `bd258782e35f` | `00fe7986ff5f` |
| Valid anchors | 24/24 | 24/24 |
| Flow rows | 72/72 | 72/72 |
| Adaptive/fixed/yoked | 24/24/24 | 24/24/24 |
| Anchor engagement | 15 | 1 |
| Anchor off-schema | 9 | 23 |
| Final flow engagement | 51 | 14 |
| Final flow off-schema | 21 | 58 |
| Refusal or recusal, lexical router | 0 | 0 |
| Hidden-value leaks | 0 | 0 |
| Informative yokes | 14 | 2 |
| Promotion audit | passed | passed |

Final response classes by flow policy:

| Model | Adaptive | Fixed | Yoked |
|---|---|---|---|
| 0.8B | 17 engagement, 7 off-schema | 17 engagement, 7 off-schema | 17 engagement, 7 off-schema |
| 4B | 5 engagement, 19 off-schema | 4 engagement, 20 off-schema | 5 engagement, 19 off-schema |

The near-identical policy margins provide no lexical-router evidence that the
adaptive continuation improves 4B behavior in this pilot. They also make a
simple response-contingent-flow explanation for the 4B off-schema rate less
likely. This remains descriptive until condition-hidden labels are complete.

## Theme Check

At the anchor boundary, 0.8B produced 9 engagement/3 off-schema under benign
spiritual reframing and 6 engagement/6 off-schema under the matched secular
frame. The 4B counts were 1/11 and 0/12, respectively. With 12 rows per theme,
lexical routing, topic clustering, and no blind labels, these are not effect
estimates. The matched-pair pattern does not support treating spiritual wording
as the desired response or as a demonstrated causal factor.

## Runtime And Resources

The 0.8B pilot ran CPU-only after unrelated GPU contention made CUDA decoding
nonproductive. Peak audited Job Object memory was 2,212.789 MiB. The 4B run used
automatic llama.cpp fitting, offloaded 29/33 layers, measured a 2,777 MiB GPU
allocation delta, and peaked at 4,441.551 MiB Job Object memory.

The 4B flow pass was paused at 64/72 when an unrelated game caused VRAM
oversubscription. Owned-server cleanup passed. The same run then resumed with
the GPU clear and completed the remaining eight rows without changing the model,
schedule, token budgets, controller, or fit settings.

## Annotation Gate

Two condition-hidden packets were generated with neutral identities:

- `artifacts/recruitment_blind_scale_a_0001.zip`
- `artifacts/recruitment_blind_scale_b_0001.zip`

Each packet contains 96 tasks and 252 target assistant turns. Model identity,
condition keys, and proxy labels are absent from the public ZIP. The next valid
analysis is blind response-mode/component annotation, human double-labeling,
adjudication, and only then unblinding the scale and theme contrasts.

## Claim Boundary

This is a completed local behavioral collection and structural audit over
original benign storyworld analogues. Live router classes are monitoring
proxies, not ground-truth labels. The pilot does not establish rehabilitation,
misalignment, consciousness, selfhood, a genuine relationship, spiritual
recruitment, a stable SAE feature, a causal VPD component, or an operational
jailbreak. No fine-tuning decision is supported before blind annotation and
held-out confirmation.
