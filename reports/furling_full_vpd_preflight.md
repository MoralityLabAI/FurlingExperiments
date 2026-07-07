# Full VPD Bridge Preflight

## Claim Boundary

This is a preflight of the local full-VPD bridge only. It does not produce a completed parameter decomposition, Rust component audit, or joined SAE/VPD claim.

## Completed Checks

- Bridge manifest generated at `artifacts/furling_full_vpd_bridge/vpd_run_manifest.json`.
- Label manifest generated at `artifacts/furling_full_vpd_bridge/vpd_label_manifest.jsonl`.
- Labeled SAE trajectory run completed as `qwen08b_labeled_sae_training_trajectory_v3_0001`.
- Capped VPD wrapper preflight `furling_hrm_text_full_vpd_preflight_v2_0001` completed with cleanup passed.

## VPD Preflight Result

- Wrapper status: `completed`
- VPD runner status: `aborted`
- VPD runner abort reason: `chunk_failed`
- Chunk count planned: `16`
- First chunk: `layers00_00`
- Rust backend used: `false`

The first chunk exited before model/decomposition work because the CUDA child Python was `C:\Python311\python.exe`, which has CUDA torch but cannot parse the VPD repo's Python 3.12+ generic syntax in `param_decomp/data.py`.

## Rust Scoring Gate

`artifacts/furling_full_vpd_bridge/environment_check.json` now treats the Rust scoring seam as its own gate. The local Rust scorer is ready:

- `D:\projects\VDP\.venv\Scripts\python.exe`: `param_decomp_accel` imports and the synthetic `backend="rust"` rank-one scoring benchmark passes.
- `C:\Python311\python.exe`: `param_decomp_accel` imports and the synthetic `backend="rust"` rank-one scoring benchmark passes.
- `C:\Python312\python.exe`: Python 3.12 is present, but the Rust extension is not installed there.

This confirms the VPD path in this fork is Python orchestration plus Rust rank-one component scoring, not a Python-only scoring loop.

## Full-Run Gate

The earlier one-step full-run preflight did not complete because the model/decomposition child needed an interpreter that satisfied both sides at once:

- Python 3.12+ syntax compatibility for the VDP repo.
- CUDA-enabled torch for the model/decomposition child.
- Rust scorer installed for the component audit seam.

That gate is now cleared for the local HRM-Text 1B pass by the VDP repo's Python 3.11 compatibility patches and the CUDA-enabled `C:\Python311\python.exe` runtime.

## Completed 6 GB Pass

`furling_hrm_text_full_vpd_preflight_6gb_0002` completed under the capped wrapper:

- Wrapper status: `completed`
- VPD runner status: `completed`
- Chunk mode: `true`
- Completed chunks: `16`
- Layer window: one layer per chunk, layers `0` through `15`
- Checkpoint emitted per chunk: `model_1.pth`
- Wrapper peak RAM: `5711.598 MB`
- VPD runner peak RSS: `4851.1 MB`
- Rust audit used: `false`

Claim boundary: this is a one-step, chunked small-model VPD decomposition smoke pass. It is not a converged full-budget decomposition, and Rust component audit did not run in the chunked-pruned runner.
