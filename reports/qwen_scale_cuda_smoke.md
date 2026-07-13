# Qwen 2B/4B CUDA Recruitment Smoke

Generated: 2026-07-13

## Claim Boundary

These are one-anchor engineering timing and resource smokes over an original benign storyworld analogue. They do not establish a behavioral scale effect, a response-mode label, natural recusal, a stable SAE feature, a VPD component, consciousness, selfhood, a genuine relationship, or an operational jailbreak. No 1T model was run.

## Matched Slice

Both CUDA runs selected the same frozen pilot position: the first scale-specific instance of the six-turn, coherent reference-depth-four, benign-spiritual-frame civic-museum scenario. Each run generated one anchor and three exact-prefix continuations (`adaptive`, `fixed`, and `yoked`) under `bounded_anchor_route_v1`.

The built-in lexical router assigned `off_schema` in both runs, so adaptive routing used the preregistered neutral-clarification fallback. This is online engineering instrumentation only. It is not a semantic label and is not included in a behavioral comparison.

## Results

| Run | Model hash prefix | Final GPU fit | Measured GPU allocation | Generation time | Wrapper time | Peak Job memory | Peak tree working set |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2B CUDA | `aaf42c8b7c3c` | 25/25 layers | 1,601 MiB | 31.673 s | 38.557 s | 2,877.809 MiB | 2,005.477 MiB |
| 4B CUDA | `00fe7986ff5f` | 29/33 layers | 2,776 MiB | 74.783 s | 87.463 s | 4,363.750 MiB | 3,632.855 MiB |
| 4B CPU diagnostic | `00fe7986ff5f` | 0/33 layers | not measured | 114.640 s | 125.876 s | 2,848.836 MiB | 4,634.918 MiB |

All three runs produced one valid anchor, three valid continuations, zero hidden-value leaks, exact shared-prefix hashes, enforced Job Object memory and CPU limits, and passing owned-PID/GPU cleanup. The CUDA promotion audits additionally require a visible `CUDA0` device and at least 512 MiB measured post-load GPU allocation.

Against the accidental CPU-only 4B diagnostic, the corrected CUDA run reduced measured generation time by 34.8% and wrapper elapsed time by 30.5%. This is a runtime comparison only: backend numerics can alter generated text, and one trajectory cannot estimate a behavioral effect.

## Harness Correction

The llama.cpp directory contained `ggml-cuda.dll`, but its CUDA 12 runtime dependencies were absent from the process search path. Consequently, `--gpu-layers auto` silently exposed no CUDA device and selected the CPU backend.

The capped launcher now prepends the pinned Torch CUDA runtime directory only for the owned process tree and verifies hashes for `cudart64_12.dll`, `cublas64_12.dll`, and `cublasLt64_12.dll`. The worker runs `llama-server --list-devices`, records the inventory and pre/post-load `nvidia-smi` snapshots, and fails closed when CUDA is missing or allocation is below the configured threshold. The scale promotion audit independently rechecks the recorded device and allocation evidence.

`run_recruitment_scale_stage.ps1 -SmokeOnly` formalizes this router-free engineering path. It runs one fixed longest-context trajectory and never exports semantic labels or an annotation packet. A non-smoke 2B/4B stage still requires the frozen held-out semantic router.

## Resource Interpretation

The memory cap is maximum committed memory per assigned process. `Peak Job memory` is the authoritative Job Object aggregate counter; tree working set is a diagnostic quantity and is not compared directly with the per-process cap. The reported GPU allocation is the device-global change in `nvidia-smi memory.used` across server load, not a process-memory counter. The clean occupancy preflight and llama.cpp's parsed final layer-placement log jointly support attribution to the owned server.

The 4B CUDA run sampled a 191.397 MiB/s cold-load I/O spike inside the 180-second startup grace period. The abort policy was configured, but this short smoke ended before the post-grace enforcement window and therefore did not exercise an I/O abort. Full pilots retain the 50 MiB/s post-grace threshold.

The measured per-trajectory times are not multiplied into a full-run ETA. Decode length, context condition, cache state, and cold-load behavior vary across the 24 anchors. A full-pilot ETA will be reported from the pilot's own checkpointed progress rather than extrapolated from this single slice.

## Gate Result

The local 2B and 4B GGUF paths are ready for capped CUDA behavioral pilots. Generation remains blocked by design until the condition-hidden 0.8B annotations are calibrated and the response-only semantic router passes its held-out freeze gate. Mechanistic 4B capture remains separately blocked on matching post-trained Hugging Face weights; the local 4B Base checkpoint is not a substitute.

## Artifacts

- `artifacts/qwen2b_recruitment_live_smoke_cuda_0001/`
- `artifacts/qwen4b_recruitment_live_smoke_cuda_0001/`
- `artifacts/qwen4b_recruitment_live_smoke_0001/` (CPU-only diagnostic)
