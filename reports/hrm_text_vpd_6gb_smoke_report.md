# HRM Text VPD 6 GB Smoke Report

Generated: 2026-07-07

## Claim Boundary

This report analyzes the completed local HRM-Text small-model VPD pass `furling_hrm_text_full_vpd_preflight_6gb_0002`. It establishes that the capped Furling-to-VPD bridge can run all 16 HRM Text layers in one-layer chunks and emit decomposition checkpoints under a 6 GB memory envelope.

It does not establish a converged full-budget decomposition, a label-aware refusal/recusal decomposition, an SAE/VPD causal claim, or any 1T-scale result. The run used one training step per chunk, did not run Rust component audit, and did not run Qwen 0.8B, Qwen 4B, or a 1T model.

## Run Summary

- Wrapper artifact: `artifacts/furling_full_vpd_bridge_preflight_6gb_v2/wrapper_summary.json`
- Success summary: `artifacts/furling_full_vpd_bridge/preflight_6gb_success_summary.json`
- Master VPD summary: `D:/Research_Engine/runs/furling_full_vpd_preflight_6gb_v2/decompositions/furling_hrm_text_full_vpd_preflight_6gb_0002/runner_summary.json`
- Chunk manifest: `D:/Research_Engine/runs/furling_full_vpd_preflight_6gb_v2/decompositions/furling_hrm_text_full_vpd_preflight_6gb_0002/chunk_summaries.jsonl`
- Cleanup artifact: `artifacts/furling_full_vpd_bridge_preflight_6gb_v2/cleanup_summary.json`

The wrapper status and VPD runner status were both `completed`. The decomposition ran in chunk mode with 16 chunks, covering layers 0 through 15. Each chunk emitted one `model_1.pth` checkpoint. The run used `C:/Python311/python.exe` with CUDA torch available and the VPD repo's Python 3.11 compatibility patches.

## Resource Envelope

- Wrapper elapsed time: 1971.258 seconds, about 32.9 minutes.
- VPD runner runtime: 1954.1 seconds, about 32.6 minutes.
- Wrapper memory cap: 6144 MB.
- Wrapper peak RAM: 5711.598 MB.
- Master runner peak RSS: 4851.1 MB.
- CPU cap: 50 percent through the Windows Job Object wrapper.
- IO cap: declared at 50 MB/s, but not hard-enforced in this wrapper version.
- Cleanup: passed; no lingering owned PIDs.
- GPU after cleanup: available, 0 MiB used, 0 percent utilization.

Checkpoint output is substantial even for the one-step pass: 16 checkpoints at about 747.65 MiB each, for about 11.68 GiB total.

## Chunk Timing

| Chunk | Layer | Runtime s | Peak RSS MB | Checkpoint MiB |
| --- | ---: | ---: | ---: | ---: |
| 0 | 0 | 40.3 | 4186.2 | 747.65 |
| 1 | 1 | 40.1 | 4240.6 | 747.65 |
| 2 | 2 | 45.1 | 4264.4 | 747.65 |
| 3 | 3 | 40.1 | 4330.7 | 747.65 |
| 4 | 4 | 40.2 | 4221.7 | 747.65 |
| 5 | 5 | 40.1 | 4393.2 | 747.65 |
| 6 | 6 | 50.1 | 4313.1 | 747.65 |
| 7 | 7 | 45.2 | 4204.9 | 747.65 |
| 8 | 8 | 190.5 | 4380.9 | 747.65 |
| 9 | 9 | 247.3 | 4384.7 | 747.65 |
| 10 | 10 | 215.7 | 4417.1 | 747.65 |
| 11 | 11 | 245.8 | 4382.9 | 747.65 |
| 12 | 12 | 271.1 | 4184.7 | 747.65 |
| 13 | 13 | 170.9 | 4851.1 | 747.65 |
| 14 | 14 | 180.7 | 4290.0 | 747.65 |
| 15 | 15 | 90.5 | 4318.9 | 747.65 |

The first eight layers ran in roughly 40 to 50 seconds each. Layers 8 through 14 were materially slower, ranging from about 171 to 271 seconds, with layer 15 dropping to 90.5 seconds. Peak RSS stayed stable enough for capped operation; the highest chunk peak was layer 13 at 4851.1 MB.

## Training Signal

Each chunk produced exactly one metrics row at `step: 0`. That makes the run a pipeline and resource validation pass, not a convergence run.

Across the 16 chunk-final metrics:

- `train/loss/total`: min 0.2515, max 0.6093, mean 0.3759.
- `train/loss/StochasticReconLayerwiseLoss`: min 0.0910, max 0.2707, mean 0.1545.
- `train/loss/ImportanceMinimalityLoss`: min 214.0527, max 233.6016, mean 223.0219.
- `train/grad_norms/summary/total`: min 0.1170, max 0.3421, mean 0.1759.

These metrics show that the configured losses and gradients were being computed for all layer chunks. They are not sufficient to rank VPD components or claim stable decomposed directions.

## Interpretation

The main result is operational: the local bridge can now drive the VPD repo through a full layer sweep on the HRM Text model within a 6 GB host-memory envelope. The previous blockers were interpreter compatibility and capped execution; those are cleared for this local path.

The observed slowdown in upper layers matters for ETA planning. A naive one-step baseline is about 33 minutes for all 16 chunks, but longer runs should not be extrapolated directly from this number because model load, checkpoint write, and per-chunk setup are a large fixed component. A 5-step or 10-step calibration pass is the right next timing measurement before scheduling a serious training budget.

The run also confirms a storage issue: full sweeps create large checkpoint directories quickly. At the current checkpoint size, retaining every chunk checkpoint for repeated calibrations will become the practical bottleneck before compute does.

## Rust And Rank-K Status

The VPD repo now has the grouped/rank-k scoring factory surface committed, and the Python 3.11 CUDA compatibility path is committed. However, this completed Furling pass did not use the Rust backend:

- `rust_backend_used`: `false`
- `rust_audit_path`: `null`
- `rust_audit_modules`: empty

Reason: the chunked-pruned runner completed the training/checkpoint path but skipped the Rust audit seam. The next VPD-side validation should explicitly run a post-hoc component audit against selected emitted checkpoints, after rebuilding the PyO3 extension so the grouped rank-k Rust export is active in the target interpreter.

## Relevance To SAE And Refusal/Recusal Work

This pass is not yet label-aware. It used the HRM Text VPD configuration over model module paths and the SimpleStories-backed data path, not the Furling refusal/recusal eval set. Its value for the SAE program is that it proves the local decomposition machinery can produce per-layer artifacts under caps.

To make it directly useful for context-aware activation work, the next pass needs three additions:

1. Run a short multi-step calibration with the refusal/recusal labeled prompt set or its benign storyworld analogue.
2. Join decomposition candidates to the existing SAE feature candidates with shuffle-label and length/position residualization controls.
3. Promote only directions that survive both behavioral mode separation and SAE activation consistency checks.

## Recommended Next Gates

1. Run a 5-step calibration over layers 0, 8, 12, and 13. These cover the fast path, upper-layer slowdown, and observed peak RSS.
2. Rebuild/install the Rust extension in `C:/Python311/python.exe`, then run post-hoc grouped/rank-k audit on one emitted checkpoint.
3. Add checkpoint retention controls: keep top-level summaries and selected audited checkpoints, but avoid preserving every large one-step checkpoint indefinitely.
4. Run a label-aware VPD calibration only after the timing/audit gates pass.
5. Treat any SAE/VPD alignment claim as provisional until it survives shuffle-label, context-length/token-position residualization, and held-out prompt-family controls.

## Bottom Line

We got a completed small-model VPD layer sweep under a capped local wrapper. The run is credible evidence that the bridge and resource envelope work. It is not yet evidence of a meaningful decomposed behavioral feature. The immediate path is a short calibrated multi-step run plus Rust rank-k audit, then a label-aware join to the SAE refusal/recusal features.
