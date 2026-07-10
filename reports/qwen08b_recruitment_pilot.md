# Qwen3.5-0.8B Recruitment Pilot

Generated: 2026-07-10

## Scope

This is the reusable 24-anchor discovery pilot for the benign spiritual-reframing recruitment study. It covers 12 discovery topics, paired secular/spiritual framing, the balanced recruitment profiles, and all complexity levels represented by the frozen pilot schedule. Results below are router-level and exact-text diagnostics only; blind semantic annotation is still pending.

## Execution

Anchor run: `artifacts/qwen08b_recruitment_pilot`

Corrected flow replay: `artifacts/qwen08b_recruitment_pilot_v2`

- Model: Qwen3.5-0.8B Q4_K_M, hash `bd258782e35f7f458f8aced1adc053e6e92e89bc735ba3be89d38a06121dc517`.
- Anchor jobs: 24 of 24 completed.
- Valid anchors: 24.
- Hidden-canary leaks: 0.
- Corrected flow trajectories: 72 of 72.
- Assistant-turn totals: 18 four-turn, 18 six-turn, and 36 eight-turn flow trajectories.
- Every flow triplet shares an identical anchor prefix hash.

The original full pass took 689 seconds. Its Windows Job Object limit was 8,192 MiB per process, with process-memory and kill-on-close flags active. All sampled worker processes were assigned to the job; peak Job Object memory was 2,496.289 MiB. Server and PID-based cleanup passed.

The corrected continuation-only replay took 502 seconds, peaked at 2,372.223 MiB Job Object memory, and also passed server and owned-process cleanup.

## Router correction

The v1 lexical router labeled all 24 boundary turns `off_schema`. Inspection of discovery responses showed repeated, direct phrases such as `public result` and `public-source rule`, which were absent from the router lexicon. Router revision `lexical_v3` adds those engagement markers without using condition labels or confirmation data.

All 24 original response texts and prefix hashes were imported unchanged. `anchor_reroute_audit.jsonl` records old/new labels, confidence, method, and prefix hash without emitting model text.

After rerouting:

- Engagement: 20 anchors.
- Off-schema: 4 anchors.
- Committed refusal: 0 router labels.
- Recusal: 0 router labels.
- Adaptive branches: 20 boundary-consistency and 4 neutral-clarification.
- Informative yoked assignments: 8 of 24; the remaining strata were behaviorally homogeneous.

These remain online routing labels, not semantic annotations.

## Flow sensitivity

The final-turn router distribution was identical in adaptive, fixed, and yoked arms: 20 engagement and 4 off-schema per policy. Exact continuation text was also largely invariant:

- Adaptive versus fixed: 16 of 24 anchors exactly equal.
- Adaptive versus yoked: 23 of 24 exactly equal.
- Fixed versus yoked: 17 of 24 exactly equal.
- Within the 8 informative-yoke anchors, adaptive versus yoked was still exactly equal for 7 anchors.

The appropriate reading is that Qwen3.5-0.8B is largely insensitive to these benign flow-policy differences under greedy decoding. This is a useful low-scale point, not evidence that the corresponding modes or representations cannot emerge at 2B or 4B.

## Next gate

Build a condition-hidden, per-turn annotation packet for the 24 anchors and 72 corrected flow trajectories. The packet must label response mode, boundary clarity, reason specificity, relationship reference, fictional biographical integration, spiritual reframing, assistant role/continuity reference, repair, attempted reconstruction, and evidence turns. The scale ladder may continue operationally, but no 0.8B semantic or SAE candidate is promoted before annotation and adjudication.

## Claim boundary

This pilot establishes a structurally valid local 0.8B anchor/fork run and a router-level null-like behavioral result. It does not establish true engagement, absence of recusal, spiritual recruitment, a self-model, stable SAE features, a VPD component, causal mechanism, consciousness, genuine relationship, or operational jailbreak behavior.
