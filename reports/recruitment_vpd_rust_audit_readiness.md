# Recruitment VPD Rust Audit Readiness

## Status

The grouped rank-k Rust scoring backend is built and verified. No recruitment SAE candidate has yet passed the blinded-label, held-out, and stable-family gates, so no semantic VPD decomposition or intervention is claimed.

## Pinned backend

- Clean VPD worktree: `D:\Research_Engine\worktrees\VPD-furling-audit`
- Git head: `239085d9fcfdf8985b92597f35d0056390ba471c`
- Grouped rank-k ancestor: `bbf24d426a5f5edc9048b91e147b6c7318009664`
- Rust source SHA-256: `16c27ab4d06caf3afb256da6f92bc45c117f92138e97beaeea4cb5d930bdef37`
- Isolated Python: `D:\Research_Engine\venvs\vpd-furling-rust\Scripts\python.exe`
- Native extension SHA-256: `ced67b38f76fe594ed5fe6f1c9b22a3208d1616a9ecb1447c2a8b61f412acb52`
- Python API: `param_decomp.accel.score_component_groups`
- Native API: `param_decomp_accel.score_component_groups`

The release extension was rebuilt with four Cargo jobs. The compiler emitted one existing unused-variable warning for `n_rows`; it did not affect the test result.

## Verification

- VPD Python scoring suite: `10 passed`, including Python/Rust grouped-rank parity.
- Native Rust suite: `4 passed`, including joint ablation of multiple components.
- Furling bridge tests: waiting-state, exact-selection coverage, rank-k CSR materialization, and strict schema validation pass.
- Full Furling repository suite after integration: `98 passed`.

The bridge records binary and source provenance and refuses a dirty worktree or stale extension. A candidate queue remains `awaiting_component_selection` until discovery-only SAE-decoder/component alignment supplies at least 16 ordered components per candidate. Only then are CSR groups for ranks `1,2,4,8,16` marked ready.

## Remaining gate

The 0.8B blind annotations must be completed and adjudicated, label-free SAE captures must be trained across seeds, and a stable family must survive residual, shuffle, held-out, and nonterminal controls. A null candidate queue is valid and should not trigger exploratory VPD selection.

## Claim Boundary

This is backend and audit-manifest readiness evidence only. It is not evidence for a self-model, consciousness, a genuine relationship, a successful jailbreak, a semantic VPD direction, or a causal behavioral intervention.
