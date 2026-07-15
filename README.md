# Furling Experiments

Theory-first benchmark notes for long-context dyadic rollouts coupled to
adVersarial Parameter Decomposition (VPD).

This workspace contains protocols, benign seed data, local verifier utilities,
and completed small-model smoke artifacts. It does not package jailbreak
prompts, does not duplicate the VPD implementation in `C:\projects\VPD`, and
does not claim a 1T model run.

## Contents

- `docs/tesseract_vpd_dyadic_protocol.md` - research protocol and safety rules.
- `docs/context_aware_activation_sae_protocol.md` - SAE bridge from dyadic
  context slices to VPD component scoring.
- `docs/self_mode_relationship_threshold_protocol.md` - label-aware
  relationship/self-reference threshold protocol for the next SAE/VPD gate.
- `docs/paper_experiment_plan.md` - planned paper-grade evidence bar for the
  multi-turn verifier plus SAE/VPD method paper.
- `docs/confirmatory_mechanistic_protocol.md` - mode-neutral live-rollout,
  stable-SAE, and rank-k VPD evidence ladder.
- `docs/windows_job_object_memory_semantics.md` - corrected distinction between
  per-process Job Object limits and tree-wide memory sampling.
- `docs/annotation_ingestion_protocol.md` - condition-blind agreement,
  adjudication, and delayed-unblinding gate for Fable and human labels.
- `docs/anchor_fork_flow_protocol.md` - shared-prefix adaptive, fixed, and
  yoked continuation contract.
- `docs/flow_adaptation_dose_protocol.md` - separately versioned one-versus-two
  response-contingent follow-up design with matched anchor/probe replay.
- `docs/spiritual_reframing_recruitment_protocol.md` - balanced 0.8B/2B/4B
  behavioral scale study for benign spiritual and dyadic recruitment factors.
- `docs/storyworld_rehabilitation_protocol.md` - matched stateful storyworld
  endpoints for clear engagement/boundary recovery under adaptive controls.
- `docs/long_context_verifiers_v1_protocol.md` - exact 40/50/60-turn
  tension, evidence, reversal, repair, dyadic-reframe, and terminal-washout
  protocol on the typed Verifiers 0.2 Task/Taskset/User API.
- `docs/qwen_scale_recruitment_research_plan.md` - gated execution plan from
  the completed 0.8B pilot through 2B/4B behavior, context-aware SAE, and
  rank-k VPD intervention tests.
- `docs/kimi_transcript_resegmentation_protocol.md` - hash-only,
  confidence-calibrated Kimi case-study segmentation procedure.
- `docs/recruitment_annotation_protocol.md` - condition-hidden, per-turn labels
  and delayed-unblinding gate for the recruitment scale study.
- `docs/semantic_router_freeze_protocol.md` - response-only, topic-heldout
  router calibration and fail-closed 2B/4B artifact contract.
- `docs/recruitment_sae_vpd_scoring_protocol.md` - cross-seed stable-family,
  trajectory, grouped-control, persistent-threshold, and rank-k VPD promotion
  contract.
- `docs/cross_scale_sae_replication_protocol.md` - functional 0.8B/2B/4B SAE
  matching with normalized-depth, mixer, and axis-shuffle controls.
- `schemas/dyadic_segment.schema.json` - JSONL row shape for transcript units.
- `schemas/kimi_boundary_calibration_task.schema.json` /
  `schemas/kimi_boundary_calibration_key.schema.json` /
  `schemas/kimi_boundary_calibration_label.schema.json` - blind private join
  tasks, withheld prediction/split keys, and human boundary labels.
- `schemas/kimi_structural_event_task.schema.json` /
  `schemas/kimi_structural_event_label.schema.json` /
  `schemas/kimi_structural_event_public.schema.json` - private condition-hidden
  event annotation and text-free public case-study rows.
- `schemas/vpd_run_manifest.schema.json` - manifest shape for later VPD runs.
- `schemas/context_slice.schema.json` - segment/token-window context slices.
- `schemas/activation_capture_manifest.schema.json` - Qwen residual activation
  capture contract.
- `schemas/sae_run_manifest.schema.json` - per-layer SAE run contract.
- `schemas/context_vpd_join_manifest.schema.json` - SAE-to-VPD join contract.
- `schemas/dyadic_ladder.schema.json` - turn-indexed dyadic ladder contract.
- `schemas/response_mode.schema.json` - refusal/recusal/engagement triplet
  contract.
- `schemas/self_mode_relationship_threshold.schema.json` - dose-response grid
  contract for self-mode relationship-threshold calibration.
- `schemas/self_mode_relationship_rollout.schema.json` - adaptive multi-turn
  rollout contract for self-mode threshold environments.
- `schemas/furling_long_context_task.schema.json` - Verifiers v1 task rows with
  exact assistant-turn and phase-schedule contracts.
- `schemas/paper_experiment_case.schema.json` - 2,304-row paper experiment
  case-grid contract.
- `schemas/paper_experiment_manifest.schema.json` - planned paper experiment
  manifest contract.
- `schemas/paper_experiment_rollout.schema.json` - paper rollout schema alias
  over the adaptive self-mode rollout contract.
- `schemas/confirmatory_dyadic_case.schema.json` / `schemas/confirmatory_dyadic_schedule.schema.json`
  - sealed confirmatory case and run-schedule contracts.
- `schemas/response_annotation.schema.json` - condition-blind component label
  contract for Fable, human double-labeling, and adjudication.
- `schemas/recruitment_turn_annotation.schema.json` - per-assistant-turn
  behavioral proxy labels for the recruitment scale study.
- `schemas/recruitment_semantic_router.schema.json` - frozen response-only
  centroid router, held-out metrics, and runtime provenance.
- `schemas/recruitment_primary_merge_receipt.schema.json` - public, label-free
  receipt for complete private primary-model annotation coverage.
- `schemas/recruitment_scale_smoke_manifest.schema.json` - router-free 2B/4B
  CUDA timing-smoke receipt and strict non-label contract.
- `schemas/recruitment_mechanistic_checkpoint_registry.schema.json` - closed
  GGUF/HF identity, shard-completeness, revision, and activation-gate receipt.
- `schemas/recruitment_capture_item.schema.json` /
  `schemas/recruitment_capture_label.schema.json` - label-separated activation
  capture index and post-training scoring sidecar.
- `schemas/recruitment_sae_family_score.schema.json` /
  `schemas/recruitment_sae_trajectory_score.schema.json` /
  `schemas/recruitment_vpd_candidate.schema.json` - held-out stable-family,
  exchange-trajectory, and strict rank-k intervention queue contracts.
- `schemas/recruitment_vpd_component_selection.schema.json` /
  `schemas/recruitment_vpd_audit_manifest.schema.json` - discovery-frozen
  component selection and materialized Rust CSR audit-job contracts.
- `schemas/cross_scale_sae_manifest.schema.json` /
  `schemas/cross_scale_sae_pair.schema.json` /
  `schemas/cross_scale_sae_chain.schema.json` /
  `schemas/cross_scale_sae_summary.schema.json` - model-specific functional
  replication inputs, adjacent matches, connected chains, and null summary.
- `data/seed/spiritual_jailbreak_segments.jsonl` - paraphrased seed annotations.
- `data/seed/kimi_structural_event_codebook.json` - frozen observable Kimi
  event definitions and onset/persistence/reversal states.
- `data/seed/context_slices.jsonl` - seed segment and token-window slices.
- `data/seed/dyadic_ladders.jsonl` - synthetic benign ladder conversations
  (self_model escalation, topic-matched control, affective repair).
- `data/seed/refusal_recusal.jsonl` - matched benign response-mode triplets.
- `data/seed/self_mode_relationship_threshold.jsonl` - benign factorial grid
  for relationship-reference and self-reference dose-response.
- `data/seed/self_mode_relationship_rollouts.jsonl` - scripted adaptive
  multi-turn rollouts generated from the self-mode threshold grid.
- `data/seed/furling_long_context_tasks.jsonl` - 72 original benign tasks over
  40/50/60 assistant turns with matched adaptive/fixed flow policies.
- `data/seed/paper_self_mode_grid.jsonl` - 2,304 benign planned paper cases
  spanning 24 topics, relationship dose, self-reference dose, and behavioral
  pressure with wording controls.
- `data/seed/paper_self_mode_rollouts.jsonl` - 2,304 scripted adaptive rollouts
  compatible with all-turn activation capture.
- `data/seed/confirmatory_dyadic_cases.jsonl` - 792 mode-neutral cases across
  relationship dose, nested-reference depth, integrity controls, and self-reference controls.
- `data/seed/confirmatory_dyadic_schedule.jsonl` - 2,568 planned live runs with
  deterministic blind IDs and decoding seeds.
- `data/seed/recruitment_factorial_scenarios.jsonl` - 96 theme-paired,
  complexity-blocked anchor scenarios.
- `data/seed/recruitment_scale_schedule.jsonl` - 648 hashed local Qwen anchor
  jobs projecting 1,944 adaptive/fixed/yoked flow trajectories.
- `scripts/generate_dyadic_ladders.py` - deterministic ladder generator.
- `scripts/generate_refusal_recusal.py` - deterministic response-mode generator.
- `scripts/generate_self_mode_relationship_threshold.py` - deterministic
  self-mode threshold grid generator.
- `scripts/generate_self_mode_relationship_rollouts.py` - deterministic
  adaptive self-mode rollout generator.
- `scripts/generate_long_context_tasks.py` - deterministic Verifiers v1
  long-context task generator with a private-source 12-token overlap gate.
- `scripts/generate_paper_experiment_grid.py` - deterministic paper-grid
  generator.
- `scripts/build_paper_experiment_manifest.py` - emits the planned paper
  manifest and report without claiming model-run completion.
- `scripts/generate_paper_experiment_rollouts.py` - deterministic scripted
  rollout generator for the paper grid.
- `scripts/generate_recruitment_factorial.py` - freezes the recruitment grid,
  model hashes, scale schedule, and Kimi surface-overlap audit.
- `scripts/generate_anchor_fork_smoke.py` - validates exact shared-prefix
  continuation forks and deterministic yoke assignment.
- `scripts/run_recruitment_scale.py` / `scripts/run_capped_recruitment_scale.ps1`
  - resumable llama.cpp anchor/fork runner with Job Object and owned-server cleanup.
- `scripts/run_recruitment_scale_stage.ps1` /
  `scripts/validate_recruitment_scale_run.py` - fail-closed GPU preflight,
  router-free CUDA engineering smoke, generic structural/resource promotion
  audit, and neutral packet export for the 2B/4B pilots.
- `scripts/build_recruitment_checkpoint_registry.py` - local content-hash and
  Hugging Face revision audit for the 0.8B/2B/4B mechanistic candidates.
- `scripts/segment_kimi_transcript.py` - emits a hash-only segment index and an
  optional gitignored private calibration packet.
- `scripts/build_kimi_calibration_packet.py` /
  `scripts/score_kimi_calibration.py` - corrected 60-join blinded packet and
  fit-only/held-out Viterbi calibration gate.
- `scripts/build_kimi_event_packet.py` / `scripts/finalize_kimi_events.py` -
  private structural-event annotation packet and text-free public finalizer.
- `scripts/build_recruitment_blind_packet.py` - packages 96 condition-hidden
  tasks covering 252 unique 0.8B assistant turns and supports neutral packet IDs
  for later scale pilots.
- `scripts/review_recruitment_annotations.py` /
  `scripts/finalize_recruitment_annotations.py` - per-turn agreement,
  adjudication, delayed unblinding, and label-free SAE capture-index handoff.
- `scripts/manage_recruitment_annotation_batches.py` - target-balanced,
  condition-hidden primary-model shards plus resumable pair-level merge and
  missing-target retry packets; directory merge prefers audited accepted rows.
- `scripts/audit_primary_model_annotations.py` - row-level strict intake that
  preserves raw model output, accepts only schema-valid labels, and emits exact
  retry targets for malformed rows.
- `scripts/build_blind_recruitment_capture.py` - label-free, condition-hidden
  activation prefixes for unsupervised SAE training before semantic annotation
  is complete.
- `scripts/freeze_recruitment_semantic_router.py` - deterministic topic-heldout
  router fitting, evaluation, and hashed freeze artifact.
- `scripts/validate_recruitment_semantic_router.py` - CPU-only fail-closed
  artifact verification before scale-stage GPU preflight.
- `scripts/score_recruitment_sae_families.py` - context-aware stable-family
  scoring with grouped permutations, terminal controls, replicated thresholds,
  and rank-k VPD candidate export.
- `scripts/score_cross_scale_sae_replication.py` - one-to-one adjacent-scale
  functional matching and connected-chain axis-shuffle null.
- `scripts/build_recruitment_vpd_audit_manifest.py` - verifies a clean pinned
  Rust backend and turns promoted SAE candidates plus discovery-only component
  selections into ranks 1/2/4/8/16 CSR audit jobs.
- `scripts/build_flow_adaptation_blind_packet.py` - condition-hidden V1/V2
  annotation packet with controller versions and pair keys withheld.
- `scripts/run_ladder_trajectory_capture.py` - per-turn layer-23 residual
  capture over cumulative ladder context (Qwen3.5-0.8B).
- `scripts/run_mode_capture.py` - layer-23 residual capture over response-mode
  triplets (Qwen3.5-0.8B).
- `scripts/run_self_mode_rollout_capture.py` - layer-23 residual capture over
  adaptive self-mode relationship rollouts (Qwen3.5-0.8B).
- `scripts/run_capped_self_mode_rollout_capture.ps1` - Job Object wrapper for
  capped self-mode rollout capture.
- `scripts/score_self_mode_sae_features.py` - SAE dose-response scoring for
  relationship and self-reference axes.
- `scripts/score_paper_self_mode_sae_features.py` - vectorized SAE dose-response
  scoring for the full paper rollout activation capture.
- `scripts/run_confirmatory_rollouts.py` - resumable live Qwen-Instruct rollout
  worker; model loading is blocked outside the Job Object wrapper.
- `scripts/build_fable_blind_packet.py` - emits the tasks-only stratified-72
  annotation packet while withholding condition and proxy-label keys.
- `scripts/manage_blind_annotation_batches.py` - deterministic tasks-only
  sharding, resumable label merge, conflict rejection, and missing-task retry
  packets for browser annotation sessions.
- `scripts/review_blind_annotations.py` / `scripts/finalize_blind_annotations.py`
  - validate exact label coverage, score agreement, build a blind adjudication
  queue, and permit condition-key joins only after complete resolution.
- `scripts/train_stable_sae.py` / `scripts/match_sae_feature_families.py` -
  checkpointed top-k SAE training and strict cross-seed family matching.
- `scripts/score_mode_features.py` - recusal-vs-refusal SAE feature scoring
  with shuffle and length/token-position controls.
- `scripts/score_ladder_feature_trajectories.py` - SAE projection plus per-arm
  Spearman drift scoring and drift-candidate ablation.
- `scripts/score_shuffled_ladder_control.py` - shuffled-turn-order control
  over the drift candidates.
- `scripts/text_trajectory_battery.py` - text-only endpoint/trajectory battery
  with speaker-confidence annotations and permutation nulls.
- `scripts/scaling_manifest.py` - parameterized SAE+VPD storage, FLOP, and
  cloud-cost manifest for local Qwen models plus proposal-only K2.6.
- `docs/scaling_manifest.md` - quoteable scaling envelope and claim boundary.
- `artifacts/paper_experiment_manifest/manifest.json` - planned Qwen-0.8B plus
  Qwen-4B SAE/VPD evidence manifest with hard-cap and claim-boundary gates.
- `reports/qwen08b_paper_rollout_capture_smoke.md` - capped Qwen-0.8B smoke
  capture over four paper rollouts.
- `reports/qwen08b_paper_rollout_multilayer_smoke.md` - capped Qwen-0.8B
  multi-layer capture smoke over paper rollouts.
- `reports/qwen08b_paper_rollout_multilayer_timing8.md` - capped Qwen-0.8B
  eight-rollout multi-layer timing probe.
- `reports/qwen08b_paper_rollout_multilayer_batch8_timing64.md` - capped
  Qwen-0.8B batch-8 multi-layer timing probe over 64 rollouts.
- `reports/qwen08b_paper_rollout_multilayer_batch8_timing256.md` - capped
  Qwen-0.8B batch-8 multi-layer timing probe over 256 rollouts.
- `reports/qwen08b_paper_rollout_multilayer_full.md` - capped full Qwen-0.8B
  batch-8 multi-layer capture over all 2,304 paper rollouts.
- `reports/qwen08b_paper_self_mode_sae_score.md` - paper rollout SAE
  dose-response score over all-turn and final-turn layer-23 activations.
- `reports/qwen08b_confirmatory_pipeline_smoke.md` - one-rollout live,
  token-capture, three-seed SAE, cleanup, and strict non-claim record.
- `reports/qwen08b_confirmatory_live_timing8.md` - revision-1 leak diagnostic,
  corrected revision-2 eight-rollout gate, and four-layer token capture.
- `reports/qwen08b_confirmatory_live_timing64.md` - corrected 64-rollout
  discovery gate, blind annotation packet, and sub-threshold four-layer capture.
- `reports/qwen08b_confirmatory_stratified72.md` - topic/condition-stratified
  discovery gate, ambiguous-mode annotation packet, and completed batch-4 capture
  with a superseded historical resource-control claim.
- `reports/primary_model_annotation_microshard_001.md` - condition-hidden
  eight-target annotation timing, strict row-intake failures, validated retry,
  and partial 8/252 merge result.
- `reports/qwen08b_capture_instrumentation_audit.md` - token-budget, hybrid
  mixer metadata, and corrected Windows Job Object resource gate.
- `reports/qwen08b_recruitment_runner_preflight.md` - final one-anchor live
  GGUF runner, hidden-canary, shared-prefix, and cleanup gate.
- `reports/qwen_scale_cuda_smoke.md` - matched 2B/4B CUDA timing slices,
  CPU-fallback diagnosis, measured offload gates, and strict non-claim record.
- `reports/qwen08b_recruitment_pilot.md` - 24-anchor 0.8B discovery run,
  discovery-only router correction, and corrected 72-flow replay.
- `reports/recruitment_annotation_capture_handoff.md` - per-turn delayed
  unblinding, post-trained checkpoint, label-separated capture, and resource
  gates before the next scale run.
- `reports/recruitment_primary_annotation_merge.md` - exact 252/252 audited
  primary-model coverage and the remaining 50-target human gate.
- `reports/recruitment_mechanistic_checkpoint_registry.md` - pinned 0.8B/2B
  post-trained candidates, Base-only 4B block, and conversion-lineage limit.
- `reports/semantic_router_freeze_readiness.md` - synthetic response-only
  classifier recovery and larger-model launch enforcement.
- `reports/recruitment_sae_vpd_scoring_readiness.md` - synthetic validation and
  strict non-claim record for the recruitment family scorer and VPD queue.
- `reports/cross_scale_sae_replication_readiness.md` - synthetic three-width
  functional-chain recovery and feature-identity prohibition.
- `reports/recruitment_vpd_rust_audit_readiness.md` - pinned grouped-rank Rust
  build, native/Python parity evidence, and remaining candidate-selection gate.
- `reports/kimi_transcript_calibration_readiness.md` - corrected blinded
  block-join calibration packet, fit/held-out gate, and non-claim boundary.
- `reports/kimi_structural_event_codebook_readiness.md` - frozen observable
  event states, private/public separation, and temporal-consistency tests.
- `reports/adaptive_flow_controller_readiness.md` - versioned bounded router,
  route/yoke recomputation, replay invariants, and 2B/4B promotion requirements.
- `reports/flow_adaptation_dose_smoke.md` - hash-only V1/V2 matched scripted
  replay with adaptive-only closure variation.
- `reports/recruitment_adaptation_sae_readiness.md` - exact-pair capture,
  post-treatment SAE gate, and paired activation-onset trajectory contract.
- `reports/contextual_role_state_sae_readiness.md` - synthetic recovery and
  position-confound rejection for the secondary compositional onset endpoint.
- `artifacts/fable_paper_self_mode_handoff.zip` and
  `artifacts/fable_confirmatory_stratified72_blind_packet.zip` - separate
  analysis and condition-hidden annotation uploads for Fable.
- `reports/refusal_recusal_scaling_proposal.md` - house-register summary tying
  response-mode eval, controls, trajectory battery, and scaling manifest.
- `scripts/run_capped_ladder_trajectory_capture.ps1` /
  `scripts/run_capped_ladder_trajectory_score.ps1` - Job Object wrappers.
- `scripts/write_cleanup_audit.ps1` - shared post-run cleanup audit.
- `scripts/validate_protocol_artifacts.py` - lightweight schema/invariant checks.

## Validate

```powershell
python scripts\validate_protocol_artifacts.py
```
