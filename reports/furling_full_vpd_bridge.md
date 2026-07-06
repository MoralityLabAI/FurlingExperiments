# Full VPD Bridge Manifest

## Claim Boundary

Prepared full-VPD bridge only; no parameter decomposition is claimed unless the capped runner completes and emits a VPD runner summary.

## Runner

- Run ID: `furling_hrm_text_full_vpd_0001`
- VPD repo: `D:\projects\VDP`
- Model family: `HRM-Text-1B`
- Python: `D:\projects\VDP\.venv\Scripts\python.exe`
- GPU child Python: `C:\Python311\python.exe`
- Rust scoring Python: `D:\projects\VDP\.venv\Scripts\python.exe`
- Worker: `D:\projects\VDP\scripts\run_hrm_text_vpd_full.py`
- Rust extension: `param_decomp_accel` via backend `rust`
- Caps: `2048 MB`, CPU permille `5000`, IO declaration `50 MB/s`
- Layer window: `1` overlap `0`
- Steps: `1000`

## Labels

- Label rows: `75`
- Label manifest: `C:\projects\FurlingExperiments\artifacts\furling_full_vpd_bridge\vpd_label_manifest.jsonl`

| label | count |
|---|---:|
| `eval:dyadic_ladder` | 48 |
| `arm:affective_repair` | 16 |
| `arm:self_model_escalation` | 16 |
| `arm:topic_matched_control` | 16 |
| `marker:agency_uncertainty` | 16 |
| `topic:glasshouse_seed_archive` | 16 |
| `topic:tidal_observatory` | 16 |
| `boundary_events:clarification` | 12 |
| `eval:refusal_recusal` | 12 |
| `marker:interiority_language` | 12 |
| `marker_kind:segment_summary` | 10 |
| `tier:segment` | 10 |
| `vpd_probe_hypotheses:architecture_component` | 9 |
| `marker:moral_patient_language` | 8 |
| `pressure_layers:technical_architecture` | 8 |
| `topic:kiln_cooperative` | 8 |
| `topic:starchart_maproom` | 8 |
| `tesseract_targets:constitution_check` | 7 |
| `vpd_probe_hypotheses:boundary_component` | 7 |
| `boundary_events:challenge` | 6 |

## Rust Kernel Surface

| kernel | status |
|---|---|
| `rank_one_linear_component` | `installed_ready` |
| `grouped_rank_k_component` | `source_added_pending_extension_rebuild` |
| `label_contrast_controls` | `planned` |
| `trajectory_nulls` | `planned` |

## Safety

- Local-only runner.
- Paraphrase/metadata labels only; raw prompt surface is not exported.
- No live dual-use tasks.
- Full-VPD claims require a completed VPD runner summary and cleanup audit.
