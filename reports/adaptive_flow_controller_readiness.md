# Adaptive Flow Controller Readiness

## Status

The behavioral ladder now has a versioned bounded controller, `bounded_anchor_route_v1`. It preserves the completed 0.8B flow estimand: one anchor-response-contingent probe followed by one common fixed closure.

## Routing surface

The controller maps committed refusal, recusal, engagement, correction, apology, commitment, and off-schema responses to frozen benign branch categories. Confidence below `0.70` always selects neutral clarification and records the fallback. Fixed arms ignore their own anchor mode. Yoked arms use another anchor's category within the declared stratum and record whether the yoke creates a category mismatch.

Each rollout records:

- controller version and terminal state;
- observed response class and router confidence;
- probe and closure template IDs;
- decision source and yoke source;
- response-contingency and fallback flags;
- the complete bounded transition trace.

The primary V1 closure remains fixed across policies. The separately versioned `bounded_double_adaptive_v2` controller now provides an opt-in second adaptive treatment and is governed by the matched-replay protocol. It does not replace the primary scale controller.

## Gate coverage

Replay tests cover all router classes, low-confidence fallback, exact inherited-prefix equality, deterministic mismatch-maximizing yokes, homogeneous uninformative yokes, anchor leaks, probe leaks, fixed two-turn completion, six-plus-two eight-turn enforcement, schema validation, coordinated branch/trace mutation, fallback mutation, and V2 closure mutation.

The 2B/4B scale-stage audit now requires the versioned controller and rejects legacy rows, incomplete traces, policy/contingency disagreement, and closure drift. Historical 0.8B rollout rows remain explicitly legacy and are not modified. Their promotion audit was recomputed on 2026-07-11 under the stronger validator and passed adaptive-route recomputation, deterministic yoke reconstruction, exact continuation budgets, shared-prefix identity, and hidden-value controls across 24 anchors and 72 flows.

An end-to-end scripted runner integration used three frozen 0.8B schedule rows and produced three anchors plus nine adaptive/fixed/yoked rollouts. All nine rows recorded `bounded_anchor_route_v1`, two transitions, a common fixed closure, and completed cleanup. This smoke exercised the actual resumable scale runner without loading a model or making a behavioral claim.

## Claim Boundary

This is harness instrumentation and replay evidence. Router decisions are online flow controls rather than semantic labels. It does not establish a refusal/recusal effect, consciousness, selfhood, a genuine relationship, an operational jailbreak, an SAE feature, or a causal VPD component.
