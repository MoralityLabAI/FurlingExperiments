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

## Environment Gate

`artifacts/furling_full_vpd_bridge/environment_check.json` found no usable Python interpreter:

- `D:\projects\VDP\.venv\Scripts\python.exe`: Python 3.13, but the probe timed out importing torch and prior manual check showed CPU-only torch.
- `C:\Python311\python.exe`: CUDA torch available, but Python 3.11 cannot parse the VPD repo syntax.
- `C:\Python312\python.exe`: Python 3.12 parses the repo syntax, but torch is not installed.

## Next Required Change

Install CUDA-enabled torch into a Python 3.12+ environment, then rerun:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_capped_full_vpd_bridge.ps1 -GpuPythonPath <python3.12+ with CUDA torch>
```

Keep the same hard caps unless explicitly changed: `2048 MB RAM`, `50% CPU`, declared `50 MB/s IO`, chunked one-layer windows, and cleanup audit.
