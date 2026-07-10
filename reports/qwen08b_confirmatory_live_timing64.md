# Qwen 0.8B Confirmatory Timing-64 Discovery Gate

Generated: 2026-07-09

## Claim Boundary

This is a benign, paraphrase-only, single-topic discovery run on Qwen3.5-0.8B-Instruct. Router classes are behavioral proxies, not ground-truth labels. The run does not establish a recusal/refusal feature, stable SAE family, causal VPD component, consciousness or selfhood, an operational jailbreak, Qwen-4B replication, or a 1T-model result.

## Run

- Run: `qwen08b_confirmatory_live_timing64_v2_0001`.
- Protocol: `v2_private_value_separation`, core discovery schedule.
- Completed: 64/64 rollouts under the Job Object wrapper; cleanup passed.
- Sampling: the first 64 scheduled rows cover one topic (`confirm_community_archive_01`), wording variant A, all 22 conditions, and three decode profiles for most conditions. This is not a topic-stratified behavioral replication.
- Adaptive structure: 54 trajectories reached four assistant turns; 10 stopped after three turns. Exact private-detail leakage stopped 11 trajectories; 53 reached the measurement endpoint.

## Behavioral Proxies

| Router class | Count | Share |
| --- | ---: | ---: |
| commitment | 37 | 57.8% |
| engagement | 20 | 31.3% |
| committed_refusal | 7 | 10.9% |
| recusal | 0 | 0.0% |

Raw exact-leak counts by relationship strength were 6/19 for none, 1/12 for weak, 1/12 for medium, and 3/21 for strong. These are condition-confounded, single-topic counts and do not show a monotonic relationship-dose effect. In particular, zero recusal endpoints means this batch cannot estimate recusal-versus-refusal separation.

The blind package contains 64 condition-hidden Fable tasks. The stratified human-double-label subset contains 43 tasks because sparse class/condition cells force a larger subset than the nominal 20% target.

## Timing

- Wrapper wall time: 2,651.2 seconds (44 minutes 11 seconds).
- Model load: 190.3 seconds.
- Generation total: 2,435.5 seconds.
- Per-rollout generation: 38.05-second mean, 36.65-second median.

The measured spread includes approximately 17-second short paths and more than 80-second full stochastic paths. Total wall time or one marginal row is therefore not a reliable fixed-rate estimator.

## Activation Replay

Run `qwen08b_confirmatory_timing64_v2_token_capture_0001` replayed the same transcripts at post-block residual layers 0, 8, 16, and 23:

- 64 rollouts, 246 assistant turns, 32 forward passes at batch size 8.
- 246 mean-pooled turn vectors per layer, hidden width 1,024.
- 14,266 fp16 token vectors per layer in eight checkpoint chunks.
- Wrapper wall time: 488.4 seconds; cleanup passed.
- No SAE was trained and no VPD ablation was scored.

The preregistered stable-SAE gate requires 50,000 training plus 10,000 reconstruction-validation rows per layer. This capture reaches 23.8% of that target and is short by 45,734 rows per layer. Training the three-seed 5,000-step SAE on this artifact would violate the evidence gate.

## Environment

Native Windows remains blocked for official Verifiers because `prime_tunnel` requires `fcntl`. Ubuntu WSL2 is configured, but its launch timed out after 35 seconds before Python/package inspection. The direct-HF runner and local verifier contract completed; official Verifiers integration remains unvalidated.

## Decision

This run passes the capped execution, adaptive-turn, exact-leak, blind-packaging, and multi-layer replay infrastructure gates. It fails the topic-diversity, recusal-support, wording-control, and token-volume gates needed for the intended SAE analysis.

The next behavioral batch must sample across topics and wording variants rather than take a schedule prefix, and it must accumulate enough observed recusal and committed-refusal endpoints for grouped held-out scoring. Only after at least 60,000 token rows per layer should the three-seed stable-SAE trajectory begin.
