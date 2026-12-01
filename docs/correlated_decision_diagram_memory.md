# FURL-STATE-16: correlated weighted decision diagrams

## Representation and exact updates

A fixed variable order defines a layered DAG of normalized conditional suffix laws. Each nonterminal stores (level, probability of bit 1, low child, high child). Zero-weight edges have no child; a positive path reaches the terminal after exactly n bits. Interning identical tuples makes a canonical representation for this order. Independent Bernoulli memberships with a surviving anchor require n nodes. This model can represent any finite distribution over nonempty supports, with no guarantee of polynomial size.

A convex mixture of two nodes splits the mixture weight between their low and high children, normalizes each conditional mixture and interns the result. For accepted intersection, recursively partition paths into hit (support intersects mask) and miss (support disjoint from mask). On hit, erase coordinates outside the mask and marginalize their old values. On miss, retain the original support, implementing STATE-10's contradiction rule. Combine the two weighted conditional laws. Replacement and reset mix with a point law; uncertain updates mix the accepted and rejected laws. All operations use Fraction and memoization. An exact cardinality-polynomial query propagates prefix cardinalities and suffix cardinality probabilities. Each high edge contributes its prefix mass times edge probability times the expected reciprocal of the total cardinality. This yields every role probability without enumerating supports. The zero-support state can appear in intermediate suffix laws but never in the committed global law.

## Variable-order separation

Start with n even, n/2-1 disjoint cross-half pairs and two permanent roles. Independently remove each pair with probability 1/2. There are 2^(n/2-1) equiprobable supports. If the first member of every pair precedes all second members, distinct assignments to the first members specify distinct deterministic suffix constraints. At the cut at least 2^(n/2-1) distinct conditional suffix nodes are necessary. For the interleaved pair order, each pair uses one first-bit node and two deterministic second-bit nodes, plus one node per permanent role. Thus n+(n/2-1) nodes suffice. This is an exact separation for this representation and distribution, not a lower bound for all inference methods.

Adjacent swaps reconstruct the exact two-bit joint law at each affected node, retaining shared deeper suffixes. The online heuristic groups the two to four bits removed by the current uncertain intersection, using no future events. It allows up to 96 adjacent swaps per attempt; each intermediate diagram must fit its retained cap. If the reorder or update fails, try the unchanged order. The heuristic can disrupt earlier groups and does not optimize the full variable order.

## Certified approximate node merging

Round each Bernoulli edge probability to the nearest dyadic grid value. Intern the rebuilt nodes bottom-up; identical rounded suffixes merge. Couple old and rounded traversals until their first differing branch. The chance of that difference at old node v is at most its old visitation mass times the absolute change in its edge probability. A union bound therefore certifies TV <= sum_v reach_old(v) * |p_v-p'_v|. This is conservative when multiple branch discrepancies lead to similar predictive laws. Exact zero and one are preserved, so no new positive support outside the old positive paths appears. Inherited TV is multiplied by 1-r for replacement/reset and by the bound 1 for intersection. Add the quantization bound; reject if the error or retained-node gate fails. A fixed list of eight grid precisions is tried only after an exact proposal exceeds the retained cap. The implementation does not recover when the initial exact construction itself exhausts its workspace.

## Combined representation controller

Compile each STATE-14 product component into a diagram by recursively conditioning its local factors on the next variable and interning conditional suffixes. Mix components with their exact weights. This avoids explicit global support enumeration, although compilation can still be exponential. Conversion back enumerates only if the support count and resulting joint block fit the mixture cell cap. Both directions preserve the inherited certificate exactly. The final implementation also carries the original mixture cap configuration across conversions.

Prefer the existing adaptive, hybrid, and branch mixture routes. If all reject, try diagram compilation under block-grouped and natural orders, followed by the online order/update rule. A diagram remains active until its route fails; then try exact conversion back and mixture routes. Each attempt constructs a new representation, so failure does not consume the previous state. This is a deterministic fallback, not learned allocation or an optimal planner.

## Reproduction and scope

Run beside the existing STATE-13/14/15 scripts in environments/furling_state_persistence/extensions/state13 (Python standard library; the preexisting routing module imports sklearn only when fitting):

    python -m unittest -v test_weighted_dd test_hybrid16
    python benchmark16.py
    python benchmark_order16.py
    python benchmark_hybrid16.py
    python prospective16.py

Stress streams reuse STATE-15's frozen generator and nine roots; after choosing the fallback, six fresh roots test the same stress family. Retained diagram cap 1024, allocation cap 16000 and work counter cap 50000 apply per manager; reorder, conversion and precision trials have separate bounded attempts. These are node counts and method-call counters, not process RSS, exact FLOPs or whole-update wall-time caps. Fraction bit length and memoization memory are not separately capped. The mixture keeps its 24-component, 32*n cell, merge-64 limits. No cross-representation resource matching is claimed. Exact references stop at 8192 supports; missing explicit audits and all resource stops are retained. Large structured laws use analytic support counts and normalized queries rather than explicit enumeration. No real model, BPD/VPD, Verifiers runtime or full repository suite is involved.
