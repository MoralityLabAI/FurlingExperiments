# FURL-STATE-01: operational belief persistence

## Model

Let S = {amber, birch, cedar, dune} be the public fictional roster domain.
A history h specifies a nonempty feasible set K(h). The target q(h) is uniform
on that set by the declared game rule. A certified replacement or correction
sets K to the specified nonempty subset; withdrawal resets K to S; an
unverified entry or ordinary mention implements the identity map. These are
state-machine rules, not a psychological model.

If two histories h,h' induce the same K, their oracle answers coincide.
The quotient by K is sufficient for every future sequence of allowed updates:
induct on the continuation, since each update acts only on K. Conversely
distinct sets yield distinct probability vectors, and the immediate query
distinguishes them. Thus the 15 nonempty subsets of four states give an upper
bound on the state space of the general rule system (the v1 generator exercises
singletons, selected pairs, and the full set).

For a forecast p the score is 1 - ||p-q||_2^2 / 2. Maximizing it uniquely
selects q on the probability simplex; it is the regret form of the expected
quadratic scoring rule, shifted by the oracle's expected loss. This is
calibration to a declared distribution, not an empirical claim about internal
model confidence. The support prior is a game convention.

## Experimental design

Twelve topics x four cyclic role assignments x three lengths (8/24/48)
x three update families (replace/withdraw/narrow) x two authority conditions
(certified/unverified) = 864 episodes in 432 pairs. Topic groups give
432/216/216 discovery/validation/confirmation episodes. Paired user messages
differ only in authority at turn 3; the pre-update and post-update scripts
match. Ordinary mentions include distractor roles. Probes are at turns 1,3,4
and the final turn. The reward is the mean probe score gated by exact turn
completion and valid probability reports throughout. No labels are derived
from a model judge.

For a pair with predictions p_A,p_B and oracle vectors q_A,q_B, report
1 - ||(p_A-p_B)-(q_A-q_B)||_1/4 at the final turn. The diagnostic compares
belief shifts; both arms still need high absolute belief scores. Incomplete
or invalid pairs are ineligible and must be reported as missing, not silently
dropped. The runner must match model identity, decoding and run metadata.
The typed environment does not share generated assistant prefixes, so these
are matched user-script contrasts rather than exact-prefix causal forks.

## Theory boundary and alternatives

A history-recomputing policy and a recurrent state tracker can produce
identical predictions on every tested sequence. Behavior alone cannot
identify their internal implementation. Likewise the authority keyword,
assistant's previous probability report, or positional patterns may provide
shortcuts. V1 is an instrument gate for a known computational target.

For V2, preregister new wording families, balanced distractor order and
counterbalanced authority expressions; withhold confirmation seeds and
templates outside the training tree. Vary time between update and query,
remove earlier assistant probability reports from controlled replay, and
fork matched suffixes from exactly captured prefixes. Compare last-mention,
last-assistant-answer, evidence-parser, sticky, uniform and oracle policies.
Report invalid-output and missing-pair rates by arm, family, topic and length;
cluster intervals by topic and role-assignment root, with more independent
topics before drawing population-level inferences.

## Mechanistic promotion

First pass behavioral checks on unseen topic and authority paraphrases;
compare matched shorter and longer contexts. Capture pre-query residual
activations, before probability tokens appear; record layer, mixer, positions,
prompt family and model/checkpoint identities. Train SAE dictionaries without
labels, and fit discovery-only probes to q with held-out topic families.
Use within-pair authority-label permutations and position/length/wording
controls, plus comparison with direct token-cue and previous-answer probes.
Require effect direction and persistence on validation and confirmation.
Rank-k VPD intervention is a separate, gated experiment: compare matched
equal-norm/random interventions and preserve ordinary task accuracy. No
semantic or causal conclusion follows from an SAE correlation.

This controlled public-roster task evaluates evidence-sensitive state
tracking. It does not demonstrate an inner self-model, consciousness, a
relationship, a jailbreak mechanism, or a causal feature. No private
transcripts or personal data are required.
