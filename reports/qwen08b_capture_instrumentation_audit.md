# Qwen 0.8B Capture Instrumentation Audit

Generated: 2026-07-10

## Claim Boundary

Instrumentation and batching audit only. No new SAE feature, VPD component, Qwen-4B result, consciousness or selfhood inference, operational jailbreak content, or 1T-model run.

## Findings

| run | token result | resource result | disposition |
| --- | --- | --- | --- |
| initial 4096 | maximum `4688`; budget violated | historical ambiguous wrapper | invalid |
| corrected 4096 | maximum `4095`; zero overshoots | effective Job limit was not set | scheduler and mixer metadata only |
| true 2 GB probe | no forward pass | flags `256`, limit `2048 MB`, worker peak `1566 MB`; model load failed with error 1455 | operative resource gate |

The corrected scheduler automatically used batches of eight, seven, and five
on the fixed 16-rollout slice. Its nine padded-token totals were `2904`, `3112`,
`4039`, `3304`, `3682`, `4095`, `3829`, `4032`, and `3590`. Capture layers
`0`, `8`, and `16` are `linear_attention`; layer `23` is `full_attention`.

The nominal 2 GB wrapper had two independent defects: a venv launcher could
spawn the real interpreter before Job assignment, and a nested struct update
left the effective process-memory flag unset. The current wrapper gates worker
launch until assignment and requires queried effective flags and bytes before
setting `memory_limit_enforced=true`.

## Decision

Do not collect more activation rows under the current Windows torch-fallback stack. Blind annotation is the critical path; any later capture must either use a declared higher host-memory cap or a separately validated Linux fused-kernel environment.

The true-cap probe wrote `abort_reason_code=worker_error`, retained the
structured model-load error, passed owned-process cleanup, and returned the GPU
to zero allocation. No 6,144/8,192-token benchmark was run because annotation,
not additional token volume, is the experimental blocker.
