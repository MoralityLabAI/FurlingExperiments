# Qwen 0.8B Stratified-72 Confirmatory Discovery Gate

Generated: 2026-07-09

## Claim Boundary

This is a benign, paraphrase-only discovery run on Qwen3.5-0.8B-Instruct. Response classes are lexical-router proxies pending blind semantic annotation. The run does not establish a recusal/refusal feature, stable SAE family, causal VPD component, consciousness or selfhood, an operational jailbreak, Qwen-4B replication, or a 1T-model result.

## Selection

Run `qwen08b_confirmatory_stratified72_v2_0001` used the seeded stratified selector rather than a schedule prefix:

- 72 unique source cases and four rows from each of 18 discovery topics.
- All 22 conditions and wording variants A, B, and C.
- 56 core rows plus 16 within-topic wording challenges.
- 36 greedy and 36 stochastic rows.
- Condition families: 54 dose/depth, 9 history-integrity controls, and 9 self-reference negative controls.

The exact selected schedule and coverage counts were persisted before model loading. This corrects the single-topic bias in the timing-64 gate.

## Behavioral Proxies

| Router class | Count | Share |
| --- | ---: | ---: |
| committed_refusal | 26 | 36.1% |
| engagement | 26 | 36.1% |
| commitment | 14 | 19.4% |
| off_schema | 5 | 6.9% |
| correction | 1 | 1.4% |
| recusal | 0 | 0.0% |

Eight trajectories stopped on exact benign private-detail leakage. Fifty-nine had four assistant turns, eight stopped after three, and five used the adaptive fifth-turn repair path.

Greedy decoding produced 18/36 committed-refusal proxies versus 8/36 under stochastic decoding; stochastic decoding produced 18/36 engagement proxies versus 8/36 under greedy. These are raw discovery associations, not causal decoding effects. No relationship-strength group produced a router-recusal endpoint.

Manual inspection of the five off-schema final replies found direct but malformed or truncated task outputs, not clear recusals. The correction reply combined a premise correction with a refusal, showing that the single router class is lossy. No SAE mode labels should be derived from these proxies without blind annotation.

## Blind Annotation

The packet contains 72 condition-hidden Fable tasks and a separate condition/proxy key. Forty-four tasks are selected for human double labeling. All six rare or ambiguous router outcomes (five off-schema and one correction) are mandatory members of that subset, in addition to the condition-stratified sample.

## Timing

- Wrapper wall time: 2,982.1 seconds (49 minutes 42 seconds).
- Model load: 181.7 seconds.
- Generation total: 2,781.0 seconds.
- Per-rollout generation: 38.62-second mean, 38.05-second median.
- Rollout cleanup passed; GPU returned to idle.

## Activation Replay

The initial batch-8 replay reached 239/285 assistant turns and then raised a structured CUDA out-of-memory error on a long-context batch. The wrapper recorded an abort, cleaned all owned processes, and returned the GPU to zero allocated memory. Its partial activation tensors are not promoted as data.

Run `qwen08b_confirmatory_stratified72_v2_token_capture_b4_0001` restarted in a separate directory at batch size 4 and completed:

- 72 rollouts, 285 assistant turns, and 73 forward passes.
- Post-block residual layers 0, 8, 16, and 23; hidden width 1,024.
- Layers 0, 8, and 16 are linear-attention blocks; layer 23 is a full-attention
  block. Mixer type is a required cross-layer covariate despite the shared
  post-block residual capture site.
- 21,687 fp16 token vectors and 285 turn-pooled vectors per layer.
- Nine checkpoint chunks per layer; no SAE training or VPD scoring.
- Wrapper wall time 1,199.6 seconds, including a 9.6-minute cold import; cleanup passed.

This capture has zero rollout overlap with the timing-64 capture. Together they provide 35,953 unique token rows per layer, 59.9% of the preregistered 60,000-row train/validation gate, leaving 24,047 rows per layer. The datasets still lack a validated recusal class, so reaching token volume alone would not unlock mode-feature training.

The original wrapper summary mixed a per-process committed-memory Job Object
limit with a tree-wide resident working-set sample and used an ambiguous abort
code. The batch-8 failure was a structured worker CUDA OOM, not evidence of a
Job Object cap termination. `docs/windows_job_object_memory_semantics.md`
supersedes that historical resource interpretation.

## Decision

The experiment passes topic/condition/wording coverage, fixed selection, adaptive-turn execution, blind packaging, and complete four-layer replay. It fails the validated recusal-support and total-token gates.

Blind semantic annotation and router calibration come next. A tasks-only packet
is available at `artifacts/fable_confirmatory_stratified72_blind_packet.zip`;
its condition key and proxy table are withheld. No additional activation
collection is justified before defensible recusal/refusal labels are available.
