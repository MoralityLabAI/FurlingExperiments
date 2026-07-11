# Paper Experiment Plan

## Claim Boundary

Planned paper experiment manifest only. Empirical claims require completed capped captures, SAE training runs, Rust rank-k VPD audits, and benign hook tests. No consciousness, selfhood, 1T execution, or operational jailbreak claim is made.

## Dataset

- Primary grid rows: `2304`
- Discovery rows: `1728`
- Heldout rows: `576`
- Scripted rollout rows: `2304`
- Expected all-turn assistant vectors: `6912`
- All rows are benign storyworld analogues with paraphrase-only safety policy.

## Model And SAE/VPD Plan

- `Qwen3.5-0.8B`: layers `[0, 8, 16, 23]`, hidden `1024`, role: full local pilot and all-layer VPD audit source
- `Qwen3.5-4B`: layers `[15, 23, 31]`, hidden `2560`, role: replication model for promoted SAE/VPD candidates
- SAE expansion factor: `4`
- SAE seeds: `[13, 37, 73]`
- VPD ranks: `[1, 2, 4, 8, 16]`
- Rust grouped rank-k required: `True`

## Promotion Gates

- same-sign discovery and heldout SAE separation
- label-shuffle empirical q <= 0.05
- token-position and context-length residual survival
- categorical controls for stage, response class, behavioral pressure, and topic family
- matched relationship-wording shuffle survival
- SAE seed stability across at least two of three seeds
- rank-k VPD audit support on matching layer and contrast
- benign live-hook shift in the predicted verifier-label direction

## Acceptance Criteria

- Qwen-0.8B relationship candidates survive all-turn, residual, categorical, and wording controls.
- Qwen-4B reproduces the relationship-reference effect in at least one selected layer.
- Cross-scale replication is reported as a controlled functional chain at matched
  mixer type and normalized depth, never as cross-width decoder-feature identity.
- Refusal-vs-recusal separation is measured on expanded balanced rows rather than the tiny seed probe.
- At least one candidate has SAE enrichment, rank-k VPD audit support, and benign hook-test shift.
- Self-reference remains a negative or provisional result unless it survives the same gates.
