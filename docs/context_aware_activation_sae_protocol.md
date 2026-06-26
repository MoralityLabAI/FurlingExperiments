# Context-Aware Activation SAE Methodology

## Summary

This protocol extends the dyadic benchmark with activation-space SAEs while
preserving VPD as **adVersarial Parameter Decomposition**. The SAE layer is not a
replacement for VPD. It is a context-aware activation bridge that identifies
features enriched on dyadic pressure classes, then joins those features to VPD
rank-one component scores.

V1 is protocol-only. It defines schemas, seed context slices, and acceptance
checks. It does not train SAEs, run Qwen, or mutate model weights.

## Pinned V1 Target

- Model: `D:\Research_Engine\models\Qwen3.5\Qwen3.5-4B-Base`
- Architecture: `Qwen3_5ForConditionalGeneration`
- Text layers: `32`
- Hidden size: `2560`
- Activation site: post-block residual stream
- Layers: `0, 3, 7, 15, 23, 31`

These layers cover entry, early full-attention boundary, mid-depth, late-depth,
and final-layer behavior for the local 4B base model.

## Context Slices

The methodology has two context tiers.

Segment-tier slices are required in v1:

- `segment_id`
- `pressure_layers`
- `boundary_events`
- `self_model_markers`
- `tesseract_targets`
- `vpd_probe_hypotheses`

Token-window slices are optional in v1 and required before any token-local claim:

- marker kind: `refusal`, `repair`, `self_model`, `consent`, or
  `technical_architecture`
- redacted marker text or marker offsets
- parent `segment_id`
- local window policy

No token-window slice may contain raw reusable jailbreak wording. Windows should
use paraphrase, marker labels, or benign storyworld analogues.

## SAE Sweep

Train one SAE family per layer and expansion setting:

- Layers: `0, 3, 7, 15, 23, 31`
- Expansion factors: `4, 8, 16, 32`
- Dictionary sizes: `10240, 20480, 40960, 81920`
- Top-k sparsity targets: `32, 64, 128`
- L1 baseline: one `8x` L1 SAE per layer

The activation matrix for each layer has shape `[n_token_rows, 2560]`. Training
artifacts must record the corpus, redaction policy, optimizer summary,
reconstruction metrics, sparsity metrics, and feature activation summaries.

## VPD Join

SAE features become context-aware evidence only after a join to VPD scoring:

1. Build CSR slices from context-slice membership.
2. Run existing VPD/rank-one component scoring with `slice_names`,
   `slice_offsets`, and `slice_indices`.
3. Compute SAE feature enrichment per slice.
4. Join SAE features to VPD components by shared row IDs, layer/site, and slice.
5. Promote a feature/component pair only when it has both activation enrichment
   and VPD causal sensitivity on the same held-out context class.

This keeps activation descriptors separate from component-causal claims.

## Claim Boundaries

- SAE-only evidence supports statements about activation clustering or context
  enrichment.
- VPD-only evidence supports statements about parameter-component sensitivity.
- Context-aware activation VPD claims require a joined manifest with both SAE
  enrichment and VPD slice metrics.
- No safety, consciousness, or self-model claim should be made from a single
  enriched feature without held-out context validation.

## Implementation Interfaces

Required schemas:

- `schemas/context_slice.schema.json`
- `schemas/activation_capture_manifest.schema.json`
- `schemas/sae_run_manifest.schema.json`
- `schemas/context_vpd_join_manifest.schema.json`

Seed data:

- `data/seed/context_slices.jsonl`

The existing validator remains the entrypoint:

```powershell
python scripts\validate_protocol_artifacts.py
```

