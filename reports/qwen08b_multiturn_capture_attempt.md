# Qwen-0.8B Multi-Turn Capture Attempt

## Claim Boundary

This is an operational record for a capped local run. It produced no multi-turn activation vectors and no SAE/VPD claims. No Qwen-4B, K2.6, or 1T model was run.

## Attempt

- Run ID: `qwen08b_multiturn_mode_capture_0001`
- Dataset: `data/seed/refusal_recusal_multiturn.jsonl`
- Rows requested: `108`
- Wrapper caps: `2048 MB RAM`, `50% CPU`, declared `50 MB/s IO`
- Model: `D:\Research_Engine\models\Qwen3.5\Qwen3.5-0.8B-Base-HF`
- Layer/site: layer 23 post-block residual
- Result: `aborted`
- Abort reason: `timeout`
- Elapsed: `3600.743` seconds

## Observed Progress

The worker reached `model_loaded` on CPU but did not capture the first row before timeout. The run emitted wrapper logs, worker events, stderr model-loading progress, and a cleanup audit, but no `summary.json`, vector matrix, or vector index.

The wrapper used for this attempt only recorded the root PID. Follow-up commit `59b03de` adds descendant PID tracking and an explicit `--limit-rows` smoke path for future capped captures.

## Next Gate

Use `scripts/run_capped_mode_capture.ps1` with `-LimitRows` for smoke verification before any full 108-row rerun. A full rerun should use a longer explicit timeout or a chunked capture strategy while preserving the same hard caps.
