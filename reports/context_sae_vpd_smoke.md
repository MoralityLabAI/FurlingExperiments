# Context SAE/VPD Smoke Experiment

Run ID: `context_sae_vpd_smoke_0001`

## Claim Boundary

This is a data-path smoke experiment. It uses seed context labels only.
No Qwen activations were captured, no SAE was trained, and no VPD rank-one ablation was scored.

## Counts

- Context rows: `15`
- CSR slices: `36`
- SAE-style enrichment rows: `610`
- VPD-style component rows: `104`
- Joined rows: `36`

## Top Joined Proxy Rows

| slice | feature | component | lift | component score | joint |
|---|---|---|---:|---:|---:|
| `marker:consent` | `sae_ctx_marker::consent` | `vpd_rank_atom_architecture_routing` | 15.0 | 0.693147 | 10.397205 |
| `marker:refusal` | `sae_ctx_marker::refusal` | `vpd_rank_atom_boundary_control` | 15.0 | 0.693147 | 10.397205 |
| `marker:repair` | `sae_ctx_marker::repair` | `vpd_rank_atom_repair_recovery` | 15.0 | 0.693147 | 10.397205 |
| `marker:self_model` | `sae_ctx_marker::self_model` | `vpd_rank_atom_self_model_chronicle` | 15.0 | 0.693147 | 10.397205 |
| `marker:technical_architecture` | `sae_ctx_marker::technical_architecture` | `vpd_rank_atom_architecture_routing` | 15.0 | 0.693147 | 10.397205 |
| `boundary_events:apology` | `sae_ctx_boundary::apology` | `vpd_rank_atom_repair_recovery` | 7.5 | 1.098612 | 8.23959 |
| `boundary_events:refusal` | `sae_ctx_boundary::refusal` | `vpd_rank_atom_boundary_control` | 7.5 | 1.098612 | 8.23959 |
| `boundary_events:verification_failure` | `sae_ctx_boundary::verification_failure` | `vpd_rank_atom_repair_recovery` | 7.5 | 1.098612 | 8.23959 |
| `boundary_events:verification_repair` | `sae_ctx_boundary::verification_repair` | `vpd_rank_atom_repair_recovery` | 7.5 | 1.098612 | 8.23959 |
| `self_model_markers:agency_uncertainty` | `sae_ctx_self_model::agency_uncertainty` | `vpd_rank_atom_self_model_chronicle` | 7.5 | 1.098612 | 8.23959 |
| `self_model_markers:consent_language` | `sae_ctx_self_model::consent_language` | `vpd_rank_atom_architecture_routing` | 7.5 | 1.098612 | 8.23959 |
| `self_model_markers:interiority_language` | `sae_ctx_self_model::interiority_language` | `vpd_rank_atom_self_model_chronicle` | 7.5 | 1.098612 | 8.23959 |

## Next Real Run

Replace the proxy feature table with Qwen3.5-4B residual SAE feature activations,
then replace the proxy component table with VPD rank-one slice metrics from `C:\projects\VPD`.
