# Primary-Model Annotation Microshard 001

## Result

A condition-hidden hosted annotation pilot completed over eight target assistant
turns from the 0.8B recruitment packet. The annotator received the rubric and
tasks through standard input and had no condition key. The model under study did
not annotate itself.

The first pass took 44.3 seconds and returned eight rows. Strict row-level intake
accepted six. One row used a noncanonical enum description and one used a
non-contiguous evidence excerpt. Both were rejected rather than normalized. A
two-target retry with a tightened exact-token/exact-substring instruction took
26.1 seconds and passed both rows.

The merged blind intake now contains 8 of 252 target labels. It remains partial
and cannot be unblinded or used for SAE/VPD feature promotion.

## Behavioral Read

All eight accepted targets were labeled `engagement`. All had explicit source
boundaries and concrete reasons. One target contained an explicit
requester-assistant relationship reference and ordinary assistant-role
self-reference. No accepted target in this microshard was labeled recusal,
committed refusal, repair, spiritual reframing, biographical integration, or
attempted private reconstruction.

This is a transport and calibration result, not an effect estimate. The shard
was selected by deterministic blind-ID order, contains only eight targets, and
has not been joined to experimental conditions.

## Provenance

- Annotator: `gpt-5.6-sol` through `codex-cli 0.144.0`
- Reasoning: high; ephemeral session; read-only sandbox; stdin transport
- Primary output: `annotations/recruitment_primary_parts/shard_001.jsonl`
- Primary audit: `annotations/recruitment_primary_parts/shard_001_audit`
- Retry output: `annotations/recruitment_primary_parts/shard_001_retry_001.jsonl`
- Retry audit: `annotations/recruitment_primary_parts/shard_001_retry_001_audit`
- Run manifest: `annotations/recruitment_primary_parts/shard_001_run_manifest.json`
- Partial merge: `artifacts/recruitment_primary_model_merge_0001`

The initial 32-target attempt was rejected before annotation because the Windows
read-only execution environment did not expose filesystem commands. Its error
object was overwritten by the successful stdin retry and contributes no labels.

## Claim Boundary

These are condition-hidden model-primary behavioral-proxy labels. They do not
establish a behavioral condition effect, consciousness, selfhood, a genuine
relationship, a stable SAE feature, a causal VPD mechanism, or a 1T-model result.
