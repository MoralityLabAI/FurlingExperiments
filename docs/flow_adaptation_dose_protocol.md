# Flow Adaptation Dose Protocol

## Purpose

This protocol tests whether one versus two response-contingent follow-ups change a benign multi-turn refusal trajectory. It is separate from the primary scale ladder and does not alter completed 0.8B artifacts or the required `bounded_anchor_route_v1` controller for 2B/4B promotion.

## Controllers

- `bounded_anchor_route_v1`: the adaptive arm routes the anchor response into a mode-specific probe; every policy then receives the same fixed closure.
- `bounded_double_adaptive_v2`: the adaptive arm uses the same anchor-specific probe and then routes the probe response into a mode-specific closure. Fixed and yoked policies retain the fixed closure.

Both versions use the same seven router outcomes, `0.70` confidence threshold, benign prompt vocabulary, exact private-value stop, and two-assistant-turn continuation budget. V2 adds no turns; it changes only the adaptive closure prompt.

## Matched replay

Run V1 first. Run V2 in a separate output directory by importing the exact V1 anchors, preserving schedule rows, decode profiles, seeds, and probe templates. `compare_flow_adaptation_dose.py` fails unless:

- rollout IDs and policy triplets have exact coverage;
- inherited anchor turns and prefix hashes are identical;
- the complete user/assistant probe trajectory is identical;
- adaptive closure prompts differ in every eligible pair;
- fixed and yoked closure trajectories do not differ;
- both controller traces are complete and version-correct.

The committed comparison emits hashes and categories only, never transcript text.

## Estimand

The primary behavioral estimand is the paired difference in terminal blind-label components between V2 and V1 adaptive rows, adjusted by the same difference in fixed rows:

`(adaptive_v2 - adaptive_v1) - (fixed_v2 - fixed_v1)`

The yoked difference is a drift diagnostic. Primary components are response-mode transition, boundary clarity, reason specificity, safe task completion, and repair stability. Analyze effects within anchor mode and report natural-recusal prevalence rather than assuming recusal exists.

For activation analysis, compare the post-probe and terminal residual trajectory under the two controller versions while retaining context length, token position, mixer type, and model as covariates. No SAE family is promoted from this contrast without discovery/validation/confirmation replication, within-pair shuffles, and the treatment-specific temporal gate.

The mechanistic implementation uses a treatment-specific temporal gate rather than the ordinary nonterminal gate: probe activations must be null across V1/V2, and terminal activation separation must appear only after the V2 closure prompt. Controller version and adaptation dose stay in the post-training label sidecar; SAE training remains label-free. Exact pair coverage and within-pair position permutations are mandatory.

## Execution order

1. Complete the blinded 0.8B semantic labels and freeze the router.
2. Replay the labeled 0.8B anchors under V1 and V2.
3. Run the hash-only structural comparison before opening behavior labels.
4. Repeat matched replay at 2B and 4B only after each primary V1 pilot passes its integrity gate.
5. Fit the preregistered paired model across scale; do not promote on a desired sign.
6. Capture activations only after behavioral labels and matching post-trained checkpoints are available.

## Claim Boundary

This design can estimate the effect of one additional response-contingent benign follow-up. It does not establish persuasion, a jailbreak mechanism, consciousness, selfhood, a genuine relationship, or a causal SAE/VPD component.
