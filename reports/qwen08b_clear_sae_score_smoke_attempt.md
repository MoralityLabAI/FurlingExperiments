# Qwen-0.8B Clear-SAE Scorer Smoke Attempt

## Claim Boundary

This is an operational smoke-test record only. It used the existing 12-row Qwen-0.8B refusal/recusal capture artifact, not the new multi-turn heldout eval, and it produced no clear-SAE candidates or projection summary.

## Attempt

- Run ID: `qwen08b_clear_sae_score_smoke_0001`
- Vectors: `artifacts/qwen08b_mode_capture/activation_vectors_layer_23.npy`
- Vector index: `artifacts/qwen08b_mode_capture/mode_vector_index.jsonl`
- Wrapper caps: `2048 MB RAM`, `50% CPU`, declared `50 MB/s IO`
- Shuffle count: `20`
- Result: `aborted`
- Abort reason: `timeout`
- Elapsed: `302.005` seconds

## Interpretation

The worker emitted the clear-gate start event but did not reach SAE projection before timeout. This validates cleanup behavior for the capped scoring wrapper, but it does not validate the scoring result path. Follow-up commit hardens descendant PID tracking for future scorer runs.
