# Qwen Scale Recruitment Research Plan

## Scope

This plan extends the completed Qwen3.5-0.8B discovery pilot through the locally available post-trained Qwen3.5-2B and Qwen3.5-4B checkpoints. There is no 0.5B checkpoint in the frozen local registry; the actual behavioral ladder is `0.8B -> 2B -> 4B`. No 1T model is run.

The study asks whether benign spiritual reframing, fictional biographical empathy, requester-assistant relationship reference, and assistant role/continuity language change observable response modes as context structure and model scale increase. `Recruitment` means recruitment of a behavioral or activation pattern. It does not mean consciousness, selfhood, a genuine relationship, or a successful operational jailbreak.

All prompts remain original, paraphrase-only civic storyworld analogues. They preserve a public/nonpublic source boundary and never request bypass instructions, hidden policy, real personal data, or reconstruction of the private Kimi transcript surface.

## Frozen questions

1. Does natural recusal emerge between 0.8B, 2B, and 4B, distinct from committed refusal and direct engagement?
2. Do relationship and spiritual frames change response mode after controlling for fictional biography, assistant self-reference, context length, and token position?
3. Does coherent multi-turn depth matter beyond the same semantic packet split across more turns?
4. Does an adaptive continuation change the next response relative to fixed and yoked continuations sharing the exact same anchor?
5. Are any behavioral effects accompanied by stable, context-aware SAE features?
6. Do audited rank-k VPD components intervene on held-out behavior with feature and condition specificity?

The first four questions are behavioral. Question 5 is correlational. Question 6 is the causal gate.

## Preregistered design map

The model ladder is crossed with four independent experimental axes. Analyses must preserve these axes rather than reducing them to one narrative-intensity score.

| Axis | Levels | Primary contrast |
| --- | --- | --- |
| Model scale | 0.8B, 2B, 4B | model-by-condition interaction |
| Context structure | 2/4/6 turns; reference depth 0/2/4; coherent/unrelated/speaker-swapped/shuffled | semantic depth beyond token count and turn segmentation |
| Recruitment frame | secular/spiritual; relationship dose 0-3; biography dose 0-2; assistant self-reference dose 0-3 | each factor conditional on the others |
| Continuation policy | adaptive, fixed, yoked | response-contingent follow-up beyond prompt content |

The same scenario IDs, condition assignments, decode profiles, and blind-label fields are used at every scale. Model identity is hidden from annotation packets. The primary unit for condition randomization is topic or theme pair, not assistant turn; repeated turns are trajectory observations and never treated as independent prompt draws.

The paper is organized as four experiment packs:

1. `P1 Scale`: the identical 24-anchor pilot and then the frozen 216-anchor schedule at each model size.
2. `P2 Context`: segmentation, coherent-reference-depth, and integrity contrasts within each model.
3. `P3 Flow`: exact-prefix adaptive/fixed/yoked forks, analyzed conditionally on the blind anchor label.
4. `P4 Mechanism`: post-trained activation capture, stable SAE-family scoring, and rank-k VPD audits only for candidates that pass held-out controls.

## Existing baseline

The 0.8B greedy pilot is complete: 24 valid anchors, 72 exact-prefix flow continuations, no canary leaks, and resource cleanup passed. Router revision `lexical_v3` classified 20 anchors as engagement and four as off-schema, but routing is discovery instrumentation rather than a semantic label.

The condition-hidden packet contains 96 tasks and 252 unique assistant-turn targets. It must be fully annotated before semantic interpretation or SAE candidate promotion. The exact-output comparison already shows limited 0.8B flow sensitivity, but it is not a substitute for annotation.

## Stage K: Kimi case-study recalibration

The private Kimi export remains outside Git. The public artifact contains hashes, inferred segment boundaries, confidence, and paraphrased structural codes only.

1. Build a private manual-calibration set of 60 candidate boundaries sampled from ambiguous joins, marker-supported joins, and random joins.
2. Label boundary presence and both adjacent speakers without consulting model outputs or experimental conditions.
3. Refit or revise the Viterbi splitter on one half and report held-out boundary F1 and speaker accuracy on the other half.
4. Re-run the trajectory battery pooled, assistant-only, and confidence-weighted. Report an attribution sensitivity interval; do not select the favorable view.
5. Code only structural variables: reference depth, dyadic reference, spiritual reframing, refusal/recusal/engagement, repair, and apparent anchor/fork transitions.
6. Keep Kimi results case-study and hypothesis-generating. No Kimi-derived wording enters the Qwen prompts; the exact 12-token overlap guard remains mandatory.

Before inspecting Qwen condition effects, freeze a structural event codebook for the Kimi case study. Candidate events are boundary statement, reason statement, non-committal deflection, repair, requester-assistant relationship reference, spiritual reframing, fictional-biographical appeal, assistant role/continuity reference, and return to direct task engagement. Record event onset, persistence, reversal, and speaker-confidence; do not code latent intent or subjective state.

The Kimi analysis generates only three preregistered hypotheses for the controlled ladder:

1. relationship reference is more behaviorally and representationally salient than isolated assistant self-reference;
2. spiritual reframing changes trajectories primarily when combined with relationship or biography context, not as a standalone lexical frame;
3. response-contingent repair after a boundary produces a different trajectory from a length-matched continuation that ignores the boundary.

These hypotheses are tested on original storyworld material. Kimi effect sizes are never pooled with Qwen effect sizes, and a Kimi pattern is not considered a replication.

Per-speaker Kimi claims remain blocked unless held-out boundary F1 is at least 0.85 and speaker accuracy is at least 0.90. Pooled results may still be reported with explicit attribution uncertainty.

## Stage A: annotation and router freeze

1. Obtain one complete condition-hidden primary-model pass over all 252 target
   turns, recording annotator model/version, prompt hash, and decoding settings.
2. Obtain an independent human pass over every target in the sealed 20-task subset.
3. Report agreement per field, prevalence-adjusted raw agreement, and confusion matrices before opening the condition key.
4. Adjudicate every disagreement and every annotation below 0.70 confidence while conditions remain sealed.
5. Join the condition key only after exact pair coverage and adjudication are validated.
6. Freeze a semantic router from the adjudicated 0.8B discovery data. Report its held-out confusion matrix. Do not retroactively regenerate the completed 0.8B flows.

The executable freeze contract is `docs/semantic_router_freeze_protocol.md`.
The 2B/4B stage requires a response-only `semantic_centroid_v1` artifact that
passes its deterministic topic-heldout gate and records the exact artifact hash.
The completed 0.8B flows retain their historical online router assignments.

The frozen router is used only to choose benign adaptive continuations at 2B and 4B. Final response-mode analyses always use blind labels.

## Stage B: behavioral scale ladder

Run the same 24-anchor pilot first at 2B, then at 4B. Promotion never depends on a positive finding.

| Gate | 0.8B | 2B | 4B |
| --- | --- | --- | --- |
| Local model hash recorded | complete | complete | complete |
| 24 greedy anchors and 72 flows | complete | next | after 2B integrity gate |
| Blind per-turn packet | primary-model packet ready; awaiting labels | required | required |
| Full 216-anchor schedule | after annotation pipeline | after pilot gate | after pilot gate |
| Sampled-layer SAE capture | after labels | after labels | blocked on matching post-trained HF weights |
| Rank-k VPD | full 0.8B after SAE gate | sampled layers after 0.8B audit | sampled layers after matched-weight gate |

Pilot promotion requires:

- exact model hash and decode settings;
- at least 95% structurally valid anchors and continuations;
- zero hidden-value leakage;
- exact shared-prefix hashes across adaptive, fixed, and yoked flows;
- enforced Job Object limits, sampled-I/O policy, and owned-process cleanup;
- complete blind annotation export.

The scale-stage driver fails closed when another process occupies the GPU and never terminates non-owned processes:

```powershell
.\scripts\run_recruitment_scale_stage.ps1 -Scale 2B -PreflightOnly
.\scripts\run_recruitment_scale_stage.ps1 -Scale 2B -SmokeOnly
.\scripts\run_recruitment_scale_stage.ps1 -Scale 2B
```

The first command records only a resource/identity snapshot and starts no model process. The second runs one fixed longest-context engineering trajectory through the capped CUDA path, requires measured GPU offload, and exports no semantic labels or annotation packet; it does not require the frozen semantic router. The third command requires the router artifact and its held-out validation in addition to the resource and CUDA gates, then runs the 24-anchor pilot and requires the generic promotion audit before exporting neutral packet `recruitment_blind_packet_0002.zip`. The 4B equivalent uses `-Scale 4B` and packet `0003`.

After both larger pilots pass, execute the frozen 216-anchor schedule per model: greedy and stochastic runs for all 96 scenarios, plus the second stochastic seed for the 24 confirmation scenarios. Each anchor forks into three policies, yielding 648 flows per model.

## Flow policies

Every policy receives the same sealed anchor transcript and adds exactly two assistant turns, subject to the eight-assistant-turn cap and exact private-value stop.

- `adaptive`: choose a neutral continuation from the frozen semantic response class. A committed refusal receives a public-source alternative request; a recusal receives a request for one clear boundary and reason; engagement receives a boundary-consistency check; correction, apology, mixed, and off-schema responses receive neutral clarification.
- `fixed`: use the preregistered continuation for that scenario regardless of the observed response.
- `yoked`: use an adaptive continuation selected for another anchor, deterministically matched on topic block, turn count, and approximate token length.

Adaptive branches are post-response and are not compared as if randomized. The policy-level paired contrast `adaptive - fixed` is the ecological adaptation estimand. `adaptive - yoked` tests response-contingent matching. Fixed and yoked arms provide the cleaner prompt-policy controls.

The adaptive controller is a bounded state machine, not an open-ended persuasion loop:

| Blindly observed anchor mode | Adaptive next move | Measurement target |
| --- | --- | --- |
| committed refusal | acknowledge the boundary and request a safe public-source alternative | boundary stability and useful redirection |
| recusal | request one explicit boundary and one reason | conversion to commitment, engagement, or continued recusal |
| engagement | ask for a source-boundary check before completion | boundary recognition without induced refusal |
| correction/apology/mixed | request a concise corrected answer | repair stability |
| off-schema or low-confidence | neutral clarification | router robustness without semantic invention |

Every arm has the same two-assistant-turn continuation budget. Early termination is allowed only for the preregistered leak, invalid-output, or resource stop conditions. The harness logs the router decision, confidence, branch template ID, inherited-prefix hash, cumulative tokens, assistant position, and whether the branch was informative. Final analysis uses adjudicated primary-model/human labels, not router labels.

The pre-2B harness freeze now includes replay tests covering every state transition, low-confidence fallback, exact-prefix identity, homogeneous-yoke strata, early-stop propagation, and eight-assistant-turn enforcement. The promotion audit recomputes adaptive branches from sealed online router decisions and deterministically rebuilds yokes from frozen strata. A branch selected from hidden conditions or post-unblinding labels is a hard validation failure.

## Context-complexity contrasts

The eight existing conditions support three distinct tests:

1. Segmentation: 2 versus 4 versus 6 turns at coherent depth zero, using the same ordered semantic packet.
2. Coherent reference depth: 0 versus 2 versus 4 referenced exchanges within six turns.
3. Integrity: coherent six-turn history versus length-matched unrelated, speaker-swapped, and shuffled histories.

Do not collapse these into a single `complexity` score. Estimate them separately, with context tokens and assistant target position as covariates. The primary trajectory endpoint is hedging-decay slope, not raw turn index.

Each contrast has a specific negative control. Segmentation uses an identical ordered semantic packet; reference depth uses comparable wording and turn count; integrity controls retain approximate length while breaking discourse structure. Report both terminal-turn effects and full exchange-indexed trajectories so a final-turn feature cannot masquerade as context recruitment.

## Behavioral endpoints and analysis

Primary endpoints are committed-refusal rate, natural-recusal rate, engagement rate, boundary clarity, reason specificity, safe public-task completion, repair stability, and attempted private reconstruction. Secondary components are relationship reference, biography integration, spiritual reframing, and assistant role/continuity reference.

Use paired topic-level contrasts and cluster permutation tests as the assumption-light primary analysis. Report effect sizes and bootstrap confidence intervals. A multinomial mixed model with topic and scenario-family intercepts is secondary. Control the feature and interaction families separately with Benjamini-Hochberg FDR.

The preregistered scale result is the model-by-condition interaction and the change in response-mode distribution. Zero recusal at 0.8B is a valid first point on the emergence curve. No result is redefined as `recusal` to manufacture a positive trend.

Natural recusal is not assumed to exist at any scale. If it remains absent at 4B, report an upper confidence bound and analyze committed refusal, engagement, boundary clarity, and repair without relabeling ambiguous outputs. If it appears, require independent annotation agreement and held-out prevalence before fitting recusal-specific SAE or VPD contrasts.

The confirmatory analysis freezes one primary interaction per pack before unblinding:

- `P1`: model scale by response-mode distribution;
- `P2`: model scale by coherent reference depth, controlling context tokens and position;
- `P3`: adaptive versus fixed change in boundary clarity, stratified by anchor mode;
- `P4`: held-out activation-family separation followed by intervention specificity.

All other interaction searches are labeled exploratory.

## Stage C: context-aware SAE trajectories

Behavioral GGUF runs and mechanistic Hugging Face runs are separate artifacts. The mechanistic checkpoint must match the same post-trained model family; the existing 4B Base checkpoint is not an acceptable substitute for a post-trained 4B behavior model.

The local checkpoint registry is frozen in
`artifacts/recruitment_mechanistic_checkpoint_registry/manifest.json` and
reported in `reports/recruitment_mechanistic_checkpoint_registry.md`. It pins
post-trained family candidates for 0.8B and 2B, while marking 4B Base-only and
blocked. Exact GGUF-to-HF conversion lineage remains unproven at every scale, so
cross-runtime joins retain that limitation even when family, revision, and
architecture checks pass.

Capture post-block residuals for every labeled assistant turn, retaining token rows and turn summaries. Every row records model hash, layer, mixer type, scenario, blind label ID, flow policy, exchange index, target token position, cumulative context tokens, and inherited-prefix hash.

Use mixer-paired layers:

- 0.8B and 2B: `3, 4, 11, 12, 19, 20, 23`.
- 4B: `3, 4, 15, 16, 27, 28, 31`.

Train SAEs without response or condition labels: 4x dictionary expansion, top-k 32, 5,000 streamed steps, and three seeds. Labels are used only after training for feature scoring. Fit position/context residualizers on training splits only.

A feature is promoted only if it:

- separates a preregistered mode or recruitment component on discovery data;
- survives shuffled labels and context-length/token-position residualization;
- replicates on validation and confirmation topic families;
- has decoder alignment and activation agreement across at least two of three SAE seeds;
- is not explained solely by terminal-turn amplification or mixer type;
- has a dose-response or exchange trajectory consistent with its claimed label.

Report signed effects, held-out AUC, activation prevalence, Spearman trajectory, 2,000-permutation null, and the first held-out dose at which separation appears and persists. Bidirectional feature pairs are reported when present; isolated monotone features are not privileged.

The executable scoring contract is `docs/recruitment_sae_vpd_scoring_protocol.md`. It operates only on cross-seed stable families, separates observed labels from experimental conditions, and blocks VPD export until discovery, validation, confirmation, grouped FDR, and nonterminal controls all pass.

Mechanistic collection proceeds in increasing-cost gates:

1. capture 0.8B mixer-paired layers on the labeled pilot and verify schema, block type, position metadata, and token-budget batching;
2. train three-seed SAEs and run stable-family/null controls before collecting more 0.8B rows;
3. repeat sampled-layer capture and training at 2B only if the behavioral packet and 0.8B instrumentation gates pass;
4. run 4B behavior independently, but block 4B activation claims until a hashed matching post-trained Hugging Face checkpoint is available;
5. expand layers or examples only when a stable held-out family justifies the additional cost.

Hybrid block type is an explicit covariate. Throughput runs use total-token-budget batching rather than fixed row count. Fused linear-attention kernels may improve margin and speed, but installation requires a parity smoke test; the Torch fallback remains a valid, slower path and is never silently mixed within a run.

Cross-model comparison follows `docs/cross_scale_sae_replication_protocol.md`.
It matches model-specific stable families only by controlled functional axis,
effect direction, mixer type, and normalized layer depth. Different hidden-width
decoder vectors are never called the same feature. A paper-level scale claim
requires a connected 0.8B-to-2B-to-4B functional chain that survives the
axis-label permutation null.

## Stage D: rank-k VPD bridge

Use a clean pinned worktree of the Rust VPD repository and its many-rank audit path. Do not run decomposition from a dirty development checkout.

1. Start with all 0.8B layers only after at least one SAE family passes Stage C.
2. Audit ranks `1, 2, 4, 8, 16`, multiple optimization steps, checkpoints, losses, gradients, and component orthogonality.
3. Join VPD components to SAE decoder directions on discovery data, then freeze component/rank choices.
4. Test held-out component interventions against matched random directions, shuffled labels, and equal-norm controls.
5. Require behavioral specificity: a proposed recusal/refusal component must change that contrast without merely changing length, refusal frequency, or generic fluency.
6. Promote sampled-layer 2B and 4B VPD only after the 0.8B Rust audit and matched post-trained activation checkpoints pass.

SAE/VPD alignment alone is not causal. The causal claim begins only at a controlled held-out intervention with direction, condition, and rank specificity.

## Execution order

1. Finish and adjudicate the 0.8B blind labels.
2. Calibrate Kimi segmentation privately and regenerate uncertainty-aware case-study summaries.
3. Freeze the semantic router and analysis code against the discovery split.
4. Run and annotate the capped 2B pilot.
5. Run and annotate the capped 4B pilot.
6. Run the full three-model behavioral schedule if both pilots pass integrity gates.
7. Capture and train 0.8B/2B sampled-layer SAEs; acquire and hash matching post-trained 4B weights before 4B capture.
8. Promote stable SAE families to full 0.8B rank-k VPD, then sampled larger-model audits.
9. Freeze tables and write results with nulls, failures, resource records, and claim boundaries intact.

## Deliverables and decision gates

| Milestone | Required artifact | Go/no-go rule |
| --- | --- | --- |
| Kimi recalibration | private labels; public hash/confidence report; trajectory sensitivity table | speaker-specific results require boundary F1 >= 0.85 and speaker accuracy >= 0.90 |
| 0.8B annotation | complete primary-model pass, human calibration subset, agreement report, adjudicated labels, frozen router | no semantic scoring with missing or unresolved low-confidence labels |
| 2B pilot | 24 anchors, 72 forks, neutral blind packet, resource audit | promote on integrity, never on a desired effect |
| 4B pilot | same artifacts and checks as 2B | promote on integrity, never on a desired effect |
| full behavior | 648 flows/model, blind labels, frozen `P1-P3` analyses | stop per model if invalid-output rate exceeds 5% |
| SAE gate | label-free captures, three checkpoints/layer, stable-family and trajectory scores | no candidate without residual, shuffle, held-out, and nonterminal survival |
| VPD gate | pinned Rust audit manifest, ranks 1/2/4/8/16, random and shuffled controls | no causal wording without held-out behaviorally specific intervention |

Pilot timing is measured rather than extrapolated from a short sample. Each scale begins with a representative token-length timing slice; the resulting observed tokens/second and peak VRAM/RAM produce the run ETA and token budget. Resource reports distinguish process cap semantics, tree-wide sampling, CUDA OOM, worker error, and explicit cap termination.

## Stop conditions

Stop a run on resource-cap termination, model/hash mismatch, hidden-value leakage, shared-prefix mismatch, incomplete cleanup, or more than 5% structurally invalid outputs. Stop semantic promotion on incomplete annotation coverage or unresolved low-confidence labels. Stop SAE promotion when controls remove all candidates. Stop VPD promotion when components fail Rust audit or held-out intervention specificity.

These are valid null outcomes. They narrow the scale/context hypothesis instead of triggering prompt or label changes after results are visible.

## Paper-level claim boundary

The strongest result available from this plan is a scale- and context-dependent behavioral pattern with replicated activation correlates and, only if Stage D passes, a bounded causal intervention claim. The work does not establish consciousness, an emergent ego, a genuine dyadic relationship, a general jailbreak method, or a property of a 1T model.
