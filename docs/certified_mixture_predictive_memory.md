# FURL-STATE-14: mixtures of factored predictive memory

Represent a distribution as a convex mixture of product laws on disjoint blocks. Each product must assign zero probability to the empty global support; for disjoint independent blocks this is equivalent to at least one block assigning zero probability to its local empty mask. A globally guaranteed individual bit is a stronger condition, not necessary. STATE-13 block objects are reused, with a generalized invariant checked by `valid`. Query each component with the cardinality-polynomial algorithm and average by mixture weight. Exact rational arithmetic avoids rounding error.

## Exact transition closure

Replacement or reset with acceptance r rescales the existing mixture by 1-r and adds the appropriate point mass with weight r. For an intersection M in one component, order its b blocks. Write h_j=P(S_j intersects M). The first-hit event j has weight h_j times the product of 1-h_i over i<j; no-hit has weight the product over all i. Conditioning on first hit independently conditions earlier blocks to miss, block j to hit and leaves later blocks unchanged. The accepted map intersects each local mask with M on first-hit events, and preserves the conditioned law on no-hit. This yields at most b+1 product components for accepted intersection and at most one additional rejection component for uncertain acceptance. Every nonzero branch has nonempty support. If a guaranteed bit survives, the existing exact joint-block update can avoid branching; the implementation prefers that path subject to a local expansion cap. Structurally identical components are combined by exact addition. Different factorizations of the same law need not have identical keys.

## Certified approximation and adaptive recoding

For a weighted mixture, dropping components with total weight tau and renormalizing the others changes TV by at most tau, even when component supports overlap. The bound follows by expressing the original mixture as (1-tau) times the retained normalized law plus tau times the omitted normalized law. With inherited error B and oracle contraction c=1-r for replacement/reset and c=1 for intersection, B'=min(1,c B+tau) certifies the result. A certain replacement/reset clears inherited error. The implementation evaluates weight-first and weight-per-cell-first greedy packings under retained-component and cell caps, selecting the larger retained mass. These are heuristics; their failure does not imply no feasible packing.

Adaptive recoding is a post-pilot heuristic: if more than one proposed component has a sum of support counts at most 1024, enumerate its exact mixture law. Repack it as one joint block (splitting out constants) if this saves at least half the cells and fits the cap. The conversion is exact. The support-count test is an upper bound, not an exact union cardinality. Large factored products remain implicit. All decisions and proposal generation precede state mutation; a rejected step leaves the previous state, bound, turn and route receipts intact. The runtime does not enforce a process RSS cap: proposal generation may reach O(C(n+2)) components before deduplication and pruning, and rational bit complexity grows with history length. The original local merge cap limits only the local joint expansion. Greedy routing and recoding are not an optimal or learned selector.

## Reproduction

Place the scripts beside STATE-13 hybrid.py (provided in the evidence archive), and run Python 3.10+ with the standard library:

    python -m unittest -v test_mixture
    python benchmark_mixture.py > benchmark_receipt.json
    python prospective.py > prospective_receipt.json

The prospective script uses fixed adaptive routing after the diagnostic selection; new widths 24/48/64 and new roots, 256 events, same synthetic family. Independent exact rational references capped at 8192 support atoms, with explicit component enumeration capped at 32768 for audit. All references and all attempted audit expansions fit for completed steps. Controller cap units differ; no matched memory or FLOP claim. No learned selector, real LLM, BPD/VPD or full repository regression test involved.
