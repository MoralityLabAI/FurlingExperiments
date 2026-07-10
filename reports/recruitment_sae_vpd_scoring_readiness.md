# Recruitment SAE/VPD Scoring Readiness

## Implemented gate

The recruitment activation pipeline now has a model-agnostic scorer for cross-seed stable SAE families. It joins activation rows to finalized labels by `label_sidecar_id`, hashes every input, and scores experimental conditions separately from observed behavioral components.

The tested axes cover relationship reference, fictional biographical empathy, spiritual framing, assistant self-reference, refusal/recusal mode, context segmentation, coherent reference depth, history corruption, and adaptive/fixed/yoked flow policy.

Promotion requires all of the following:

- membership in a decoder/activation-aligned family across at least two SAE seeds;
- discovery effect after prompt-length, token-position, exchange-position, mixer, flow, and nontarget-factor residualization;
- axis-appropriate grouped permutation with FDR at `q <= 0.10`;
- same-sign validation and confirmation effects;
- recusal/refusal AUC at least 0.70 when that axis is available;
- a nonterminal effect or no large terminal amplification;
- an explicit persistent recruitment threshold across all three splits.

Only rows satisfying the complete gate enter `vpd_audit_candidates.jsonl`, with Rust audit ranks `1,2,4,8,16` and mandatory equal-norm random-direction and shuffled-label controls.

## Verification

A synthetic file-level run loaded two distinct SAE checkpoints, projected a stable two-seed family, joined 72 labeled turn rows across discovery/validation/confirmation, performed 250 grouped permutations per axis, passed strict score and VPD-candidate schemas, and exported the deliberately injected relationship-dose candidate. A separate terminal-only construction was rejected by the terminal-amplification gate.

This verifies code behavior, not a model feature. No recruitment labels, activation capture, stable family, or VPD intervention from the live experiment exists yet.

## Current blockers

1. The 0.8B blind packet still requires complete Fable and human labels plus adjudication.
2. Activation capture must use the post-trained family-matched checkpoint and the label-separated final-only contract.
3. Three 5,000-step SAEs must be trained and matched at each selected layer.
4. The 2B behavioral pilot remains fail-closed while the non-owned Bonsai llama-server occupies most GPU memory.
5. The 4B mechanistic arm remains blocked on matching post-trained HF weights; Base weights are not accepted.

## Claim Boundary

This is scoring and intervention-preparation infrastructure. It does not identify a live-model SAE feature, establish a causal VPD direction, demonstrate a self-model, establish consciousness or a genuine relationship, or run a 1T model.
