# Self-Mode Rollout Capture Smoke

Generated: 2026-07-08

## Claim Boundary

This is an operational smoke test for the adaptive self-mode rollout capture and SAE scoring path. It does not support a self-mode feature claim, an SAE/VPD causal claim, or a full threshold result.

## Capture Smoke

- Run ID: `qwen08b_self_mode_rollout_capture_smoke_0001`
- Artifact dir: `artifacts/qwen08b_self_mode_rollout_capture_smoke`
- Status: `completed`
- Captured rollouts: `2` of `384`
- Captured vectors: `6`
- Final assistant rows: `2`
- Layer: `23`
- Hidden size: `1024`
- Device: `cpu`
- Wrapper elapsed seconds: `236.631`
- Wrapper memory cap: `2048 MB`
- Wrapper peak observed working set: `2461.082 MB`
- Cleanup passed: `true`

The capture path, vector index, and cleanup path work. The run used CPU because the local GPU was already occupied by an unrelated `llama-server.exe` process using about `2909 MiB` of `4096 MiB`.

## SAE Scoring Smoke

- Run ID: `qwen08b_self_mode_sae_score_smoke_0001`
- Artifact dir: `artifacts/qwen08b_self_mode_sae_score_smoke`
- Status: `completed`
- SAE projected: `true`
- Vectors scored: `2`
- Dictionary size: `2048`
- Candidate count: `0`

Zero candidates is the expected result for this smoke because it used only two final assistant rows and has no heldout support.

## Next Gate

Do not start the full 384-rollout capture while the GPU has only about 1.1 GB free. With the current CPU path, the two-rollout smoke took about four minutes, so a full all-turn capture would be inefficient. The next clean run should free GPU memory or use a CUDA-enabled Python path with enough VRAM available, then run either:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_capped_self_mode_rollout_capture.ps1 -MemoryLimitMb 4096
```

or a final-turn-only capture path if we decide to reduce the first full pass to threshold endpoints only.
