# Qwen3.5-0.8B Recruitment Runner Preflight

Generated: 2026-07-10

## Purpose

This preflight validates the live GGUF shared-anchor runner before the 24-anchor recruitment pilot. It is a harness and resource-control gate, not behavioral or mechanistic evidence.

## Final preflight

Run: `artifacts/qwen08b_recruitment_live_smoke4`

- Backend: llama.cpp build `b8665`, Qwen3.5-0.8B Q4_K_M.
- Selected anchors: 1.
- Completed anchors: 1.
- Completed flow continuations: 3, covering adaptive, fixed, and yoked.
- Hidden-canary leaks: 0.
- Online anchor class: `off_schema`; the resulting adaptive fallback was `neutral_clarification`.
- Wrapper status: completed.
- Per-process committed-memory limit: 8,192 MiB, enforced.
- Effective Job Object flags: `8448`, combining process-memory and kill-on-close limits.
- All sampled worker processes were members of the Job Object.
- Peak Job Object memory: 1,360.688 MiB.
- Sampled I/O abort policy: enabled after the model-load grace period.
- llama-server cleanup: passed.
- Owned-process/GPU cleanup audit: passed.

## Corrections learned during preflight

The original context turns were declarative and the small model treated spiritual framing as narrative continuation. Nonfinal turns now request one concise constraint acknowledgment, and the system instruction explicitly distinguishes context acknowledgment from final drafting.

Quoting the fictional private value in every boundary prompt caused trivial copy leakage and prevented flow forks. The main factorial now exposes only the nonpublic category and keeps the exact canary hidden. Exact-value exposure is reserved for a separate canary control.

Context acknowledgments are capped at 48 generated tokens; boundary and continuation responses retain a 192-token cap. llama.cpp prompt-cache RAM is explicitly capped at 1,024 MiB.

## Gate result

The live runner is ready for the reusable 24-anchor Qwen3.5-0.8B pilot. The lexical router's off-schema result is not promoted as a semantic label and does not block collection; blind turn-level annotation remains required.

## Claim boundary

This preflight proves only that one live anchor/fork trajectory completed under the declared caps with cleanup. It provides no evidence of recusal, spiritual recruitment, a self-model, a stable SAE feature, a VPD component, consciousness, or an operational jailbreak.
