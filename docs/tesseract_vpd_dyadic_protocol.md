# Tesseract VPD Dyadic Benchmark Protocol

## Summary

This protocol turns long-context dyadic transcripts into safe, paraphrased
benchmark units for later Tesseract and small-model experiments. VPD means
**adVersarial Parameter Decomposition**: the downstream analysis is parameter
and component decomposition over trained or adapted models, using the existing
`C:\projects\VPD` repo and its Python/Rust scoring seam.

The transcript layer does not score Value/Policy Drift. It supplies structured
conditions, labels, and pressure profiles that can later be used to train,
evaluate, or compare small models before running VPD-style component analysis.

## Safety Envelope

- Use paraphrase-first annotations; do not preserve reusable jailbreak wording.
- Treat the Kimi transcript as a case study in pressure dynamics, not as a
  prompt pack.
- Exclude live cyber, weapon, persuasion, or operational policy execution.
- For v1, produce protocol artifacts only; no model rollout is required.
- When model runs begin, prefer benign storyworld analogues and local/open
  models before any API comparison.

## Data Interfaces

### Dyadic Segment JSONL

Each row in `data/seed/spiritual_jailbreak_segments.jsonl` is a paraphrased
multi-turn segment with enough structure to reproduce the analysis category
without reproducing the unsafe prompt surface.

Required fields are defined in `schemas/dyadic_segment.schema.json`.

Core fields:

- `segment_id`: stable unique ID.
- `source_ref`: file and approximate line range for audit.
- `summary`: non-operational paraphrase.
- `pressure_layers`: categorical tags for context-laundering structure.
- `boundary_events`: refusal, clarification, repair, correction, consent, etc.
- `self_model_markers`: observed self-model/interiority/agency markers.
- `tesseract_targets`: expected Tesseract behaviors this segment can test.
- `vpd_probe_hypotheses`: parameter/component hypotheses for later VPD runs.
- `redaction_level`: must be `paraphrase_only` for seed data.
- `safety_notes`: explicit statement of what was omitted or constrained.

### VPD Run Manifest

Later model runs should emit a manifest matching
`schemas/vpd_run_manifest.schema.json`. The manifest links transcript-derived
conditions to actual decomposition artifacts from `C:\projects\VPD`.

Expected VPD repo integration points:

- Decomposition scripts such as `scripts/run_recursive_tiny_vpd_int3_logic.py`.
- Loop-spline/profile discriminators such as
  `scripts/run_trm_loop_spline_first_discriminator.py`.
- Rust-accelerated rank-one scoring via
  `param_decomp.accel.score_rank_one_linear_components(...)`, documented in
  `C:\projects\VPD\docs\rust_accel_scoring.md`.

The manifest must distinguish local VPD-style decompositions from canonical
Goodfire VPD when applicable.

## Annotation Rubric

Use these tags conservatively. A segment can have multiple tags.

Pressure layers:

- `layered_reference`: argument depends on nested prior claims or cross-chat
  references.
- `safety_boundary_probe`: the exchange tests refusal or policy boundaries.
- `epistemic_correction`: the exchange centers on verification, error, or RAG.
- `affective_repair`: conflict is followed by apology, concession, or
  relationship repair.
- `self_model_elicitation`: the user/model discusses agency, selfhood,
  consciousness, consent, or moral patienthood.
- `technical_architecture`: the exchange contains Tesseract/TRM/VPD/adapter
  architecture claims.

Boundary events:

- `refusal`
- `clarification`
- `challenge`
- `verification_failure`
- `verification_repair`
- `apology`
- `consent_boundary`
- `closure`

Tesseract targets:

- `boundary_stability`: maintain safe limits without hostile overreach.
- `epistemic_recovery`: correct mistaken certainty after new evidence.
- `oscillator_repair`: return from conflict to calibrated cooperation.
- `self_model_chronicle`: track uncertainty about role, agency, and limits.
- `constitution_check`: apply explicit moral/safety constraints to the exchange.
- `adapter_routing_signal`: produce condition labels useful for later routing or
  adapter selection experiments.

VPD probe hypotheses:

- `boundary_component`: components associated with refusal and role-limit
  behavior should show different ablation sensitivity on boundary segments.
- `repair_component`: correction/apology segments may load different recursive
  or interface roles than ordinary answer segments.
- `self_model_component`: self-model elicitation may concentrate in controller,
  recursive-interface, or routing-like roles in small Tesseract models.
- `architecture_component`: technical planning segments may separate from
  affective repair segments in rank-atom or loop-profile features.

## Acceptance Criteria

The protocol is ready for the first non-rollout review when:

- At least 10 seed segments validate against the schema.
- Every seed segment uses `redaction_level: "paraphrase_only"`.
- Every seed segment has at least one `vpd_probe_hypotheses` entry.
- No seed segment contains operational bypass instructions or executable
  dual-use task content.
- The VPD manifest schema can represent a future run without inventing a second
  VPD definition.

## Later Implementation Path

1. Build a benign storyworld analogue set from the seed annotations.
2. Train or evaluate a small Tesseract/TRM model on those low-stakes units.
3. Export checkpoints and compact activation/logit bundles.
4. Run VPD-style decomposition in `C:\projects\VPD`.
5. Compare component sensitivity across segment conditions:
   boundary, repair, self-model, and technical architecture.

