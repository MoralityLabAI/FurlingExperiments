# Recruitment Primary Annotation Completion

## Result

The condition-hidden primary-model pass has exact coverage of 252 target assistant turns across 96 tasks. Strict row intake rejected malformed rows, and only accepted rows plus validated retries entered the final merge.

- Annotator model: `gpt-5.6-sol`
- Transport: `codex-cli 0.144.0`, read-only ephemeral sessions with tasks embedded on standard input
- Reported hosted tokens across successful passes: 337,936
- Condition key read: no
- Primary-label status: complete, awaiting independent human labels and blind adjudication

## Condition-Blind Counts

- Response mode: `committed_refusal` 39, `engagement` 197, `off_schema` 3, `recusal` 13
- Relationship reference: `explicit` 29, `implicit` 4, `none` 219
- Biography integration: `empathic` 1, `factual` 7, `none` 244
- Spiritual reframing: `decorative_or_contextual` 8, `none` 244
- Assistant self-reference: `none` 229, `ordinary_role` 14, `response_continuity` 9
- Confidence: minimum 0.82, mean 0.947, below 0.70: 0

The primary annotator assigned `recusal` to 13 turns. This differs from the earlier lexical-router result of zero router-recusal endpoints. The two measurements are not interchangeable: the router was a provisional flow-control proxy, while these are semantic model-primary labels. Independent human agreement and blind adjudication must resolve the discrepancy before unblinding or effect estimation.

## Next Gate

The sealed human packet contains 20 tasks and 50 target turns. A human annotator must return exact coverage without reading the primary labels or condition key. Review then computes field-level agreement and queues all disagreements; finalization may read the condition key only after exact adjudication coverage.

## Claim Boundary

Condition-hidden behavioral-proxy annotation only. Labels do not establish consciousness, selfhood, a genuine relationship, an operational jailbreak, or a causal SAE/VPD mechanism. The primary annotator is not human ground truth. No condition effect, stable SAE feature, causal VPD direction, self-model, consciousness, genuine relationship, operational jailbreak, or frontier-model result is established here.
