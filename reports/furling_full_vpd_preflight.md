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

The earlier one-step full-run preflight still did not complete because the model/decomposition child needs an interpreter that satisfies both sides at once:

- Python 3.12+ syntax compatibility for the VDP repo.
- CUDA-enabled torch for the model/decomposition child.
- Rust scorer installed for the component audit seam.

The Rust scorer is already available locally. The remaining full-run blocker is a single Python 3.12+ environment with CUDA torch and `param_decomp_accel` installed, or an upstream runner change that keeps Python 3.13 CPU orchestration and delegates only the CUDA child to a compatible syntax/runtime path.

Rerun the capped wrapper once that interpreter exists:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_capped_full_vpd_bridge.ps1 -GpuPythonPath <python3.12+ with CUDA torch>
```

Keep the same hard caps unless explicitly changed: `2048 MB RAM`, `50% CPU`, declared `50 MB/s IO`, chunked one-layer windows, and cleanup audit.
