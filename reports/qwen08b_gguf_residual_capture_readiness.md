# Qwen 0.8B Condition-Hidden GGUF Residual Capture Completion

Generated: 2026-07-13

## Question

Can the existing benign, condition-hidden multi-turn recruitment rollouts be captured locally at comparable post-block residual sites under the 2048 MB Windows Job Object limit, without exposing behavioral labels or the condition key to the capture process?

Yes, for the Q4_K_M GGUF checkpoint-family proxy. All 252 canonical target turns were captured at four layers from an exact allowlisted payload, with per-chunk cleanup and payload-alignment receipts.

This is an infrastructure and compatibility gate. It does not test whether a feature represents refusal, recusal, relationship reference, spiritual reframing, biography, an AI self-reference, or a self-model.

## Inputs And Separation Contract

- Model: `D:\Research_Engine\models\Qwen3.5\Qwen3.5-0.8B\Qwen3.5-0.8B-Q4_K_M.gguf`
- Backend: `llama-cpp-python 0.3.19`, CPU execution
- Source: 252 condition-hidden target turns built from original benign storyworld analogues
- Capture payload: `artifacts/qwen08b_recruitment_blind_capture_gguf_payload/capture_payload.jsonl`
- Payload schema: `minimal_label_condition_free_v1`
- Maximum context: 2048 tokens
- Labels read by capture: false
- Condition key read by capture: false
- Capture layers: 0, 8, 16, and 23
- Capture tensor: `l_out-{layer}`, the post-block residual emitted by the llama.cpp evaluation graph
- Pooling: mean over the exact final target-assistant token span
- Token output: float16 token matrices plus a JSONL index; pooled output is float32

Qwen3.5-0.8B is a hybrid stack. Layers 0, 8, and 16 are linear-attention blocks; layer 23 is a full self-attention block. `mixer_type` is therefore recorded in every index row and summary. The residual site is comparable, but mixer type remains a required covariate in any cross-layer analysis.

## Implementation

`scripts/build_gguf_blind_capture_payload.py` projects the label-free capture index into an exact allowlist: 17 top-level keys and three nested turn keys (`turn_index`, `speaker`, and `text`). Relationship, self-reference, behavioral-pressure, response-class, flow-policy, condition, and annotation keys are absent. The capture worker rejects both missing and extra fields at either level.

`scripts/run_llama_gguf_residual_capture.py` uses the llama.cpp scheduler evaluation callback to request the named graph tensors. It marks all evaluated tokens as outputs while deliberately avoiding Python materialization of the vocabulary-logit matrix. This keeps the residual capture tractable under the process cap.

`scripts/run_capped_llama_gguf_residual_capture.ps1` invokes the worker through the existing Job Object wrapper. `scripts/merge_llama_gguf_capture_chunks.py` validates invariant model, layer, tensor, mixer, quantization, and source contracts before accepting only contiguous source ranges. It concatenates the small pooled matrices and indexes but leaves token matrices as ordered chunk files to avoid data duplication.

The generic wrapper now terminates only PIDs recorded in the run-owned PID manifest before its cleanup audit. It also holds an exclusive output-directory lock and treats a matching completed `run_id` as an idempotent success, preventing concurrent or sequential context-resumption replays from mutating a completed artifact. Unrelated Python, GPU, WSL, and browser processes are not targeted.

## Preflight And Capture Results

The token-only preflight covered all 252 target turns:

| Quantity | Value |
| --- | ---: |
| Total evaluated tokens | 128,359 |
| Total target-assistant tokens | 10,550 |
| Context minimum | 107 |
| Context mean | 509.36 |
| Context median | 522.5 |
| Context p95 | 783.35 |
| Context maximum | 833 |
| Truncated rows at 2048 | 0 |

The corrected residual capture covers all canonical payload rows:

| Artifact | Rollouts | Evaluated tokens | Target-token rows/layer | Elapsed | Peak process commit |
| --- | ---: | ---: | ---: | ---: | ---: |
| rows 0:40 | 40 | 20,274 | 1,686 | 360.351 s | 1,554.652 MB |
| rows 40:80 | 40 | 21,018 | 1,684 | 274.535 s | 1,555.090 MB |
| rows 80:120 | 40 | 20,155 | 1,656 | 322.657 s | 1,559.309 MB |
| rows 120:160 | 40 | 19,252 | 1,795 | 363.407 s | 1,555.383 MB |
| rows 160:200 | 40 | 20,400 | 1,645 | 285.978 s | 1,557.730 MB |
| rows 200:240 | 40 | 19,951 | 1,606 | 363.404 s | 1,553.043 MB |
| rows 240:252 | 12 | 7,309 | 478 | 107.283 s | 1,549.879 MB |
| total | 252 | 128,359 | 10,550 | 2,077.615 s | 1,559.309 MB maximum |

For every layer, the merged pooled matrix is finite with shape `[252, 1024]`; the seven token chunks contain 10,550 finite rows of width 1024; indexes are contiguous; capture IDs are unique and ordered identically across layers. Length, target-position, and mixer-type covariates are populated. The accepted full artifact is `artifacts/qwen08b_recruitment_blind_capture_gguf_rows000_252_v2/summary.json`. Its `provenance_receipt.json` hashes the exact payload, summary, matrices, and indexes after verifying that every layer's 252 capture IDs exactly match payload rows 0:252.

The summed wrapper runtime was 2,077.615 seconds, or 34.63 minutes, including seven separate model loads. Every cleanup audit passed with no lingering owned PID. The maximum authoritative per-process Job Object commit was 1,559.309 MB.

## Provenance Correction

The first provisional capture source used a compatibility rollout format containing constant placeholder fields named for relationship strength, self-reference strength, behavioral pressure, response class, and condition family. Those values did not contain the sealed condition key and were not consumed by the tensor logic, but their serialized presence made the strongest `condition_key_read=false` interpretation unnecessarily ambiguous. The compatibility builder also sorted by capture ID rather than canonical capture-index order.

The provisional residual artifacts are therefore superseded and excluded from the clean evidence chain. The v2 payload omits those fields structurally, preserves canonical order, passes an explicit forbidden-key audit, and was recaptured from row zero. The full token preflight remained exactly 128,359 evaluated tokens and 10,550 target tokens, confirming that payload projection preserved the dialogue text corpus as a whole.

A later context-resumption collision opened the same rows 120:160 memmaps twice, and a separate sequential replay produced two rows 160:200 event lineages. The already committed `artifacts/qwen08b_recruitment_blind_capture_gguf_full_v2/` merge uses those two rejected sources and is superseded. Rows 120:160 and 160:200 were recaptured into fresh `v3` directories after adding the lock/idempotency guards; only the `rows000_252_v2` merge built from those replacements is accepted.

## Failed Hugging Face Paths

Full-precision direct and automatic device-map loads each failed before inference on a 1.40 GiB CUDA allocation. Bitsandbytes NF4 direct and split loads each failed before inference on a 724 MiB CUDA allocation while process commit approached the 2048 MB limit. The cap was not raised.

Those failures do not invalidate the GGUF artifact, but the Q4 backend changes the checkpoint implementation and weight precision. Any promoted feature must replicate on a full-precision or separately justified checkpoint family before a model-level claim.

## SAE Compatibility Diagnostics

Before the provenance correction, the 8-row layer-23 token shard supported an 80-step top-k SAE smoke:

- 297 token rows: 247 train and 50 validation
- width 1024, dictionary 4096, top-k 32
- explained-variance proxy 0.651
- reconstruction MSE 0.344
- dead-feature fraction 0.792
- cleanup passed; Job Object peak memory 1,943.789 MB

A 200-step attempt on the merged 949-token shard timed out cleanly at 904.163 seconds. CUDA data readiness occurred after about 604 seconds under concurrent local load, and checkpoint 50 was emitted before timeout:

- 791 train and 158 validation rows
- explained-variance proxy 0.549
- reconstruction MSE 0.461
- dead-feature fraction 0.650
- cleanup passed; no owned process remained

The second run is retained as a structured throughput abort, not as a completed SAE. Both diagnostics predate the clean payload and are excluded from semantic scoring. Neither has enough data, optimization, seeds, or held-out confirmation to assign feature semantics.

## Immediate Gate

1. Obtain two independent human labels for the sealed 20-task packet and adjudicate disagreements without showing annotators the condition key.
2. Calibrate the primary-model behavioral annotations against the human subset, especially the 13 primary-model `recusal` labels that disagree with the earlier lexical router's zero-recusal result.
3. Join labels only after capture, then residualize context length and target-token position before feature scoring.
4. Train multi-seed SAEs on the complete token corpus; use held-out prompt families, shuffled labels, and mixer-stratified reporting.
5. Send surviving SAE directions to rank-k Rust VPD audit and intervention gates. Do not infer parameter causality from activation separation alone.

## Claim Boundary

- This pass captured Q4_K_M GGUF residuals, not full-precision Hugging Face residuals.
- All 252 condition-hidden target turns have clean-payload residual vectors; this is corpus completion, not evidence that any semantic feature exists.
- The 80-step SAE is severely undertrained; the 200-step run timed out after checkpoint 50.
- No behavioral label or condition key was used during capture or SAE optimization.
- Primary-model annotations are behavioral proxies and have not yet been calibrated against two human labelers.
- No feature has survived label shuffle, context-length/token-position residualization, held-out-family replication, cross-seed matching, and mixer-stratified analysis on this corpus.
- No Rust rank-k VPD audit or parameter-subset intervention was run on these GGUF features.
- Nothing here establishes a self-model, identity state, relationship representation, consciousness, or a causal mechanism. The result is a cap-compliant route to collect the measurements needed to test narrower behavioral hypotheses.
