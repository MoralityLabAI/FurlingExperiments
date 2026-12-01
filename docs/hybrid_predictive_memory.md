# FURL-STATE-13: hybrid block and sparse predictive memory

## Exact block representation

A support is a nonempty bit mask. Partition all n role bits into disjoint blocks B_j. A block is a finite rational distribution on local masks (including zero); the joint support distribution is the product of the block laws. At least one bit must be guaranteed present, so the global support is never empty. Deterministic bits use singleton one-cell blocks. Independence across blocks is an invariant established by construction, rather than inferred from pairwise correlations.

For an accepted intersection with mask M, the oracle maps S to S intersect M if nonempty, otherwise preserves S. If some guaranteed-present bit lies in M, the empty-intersection branch is impossible. For a certain intersection, push each factor through its own bitwise intersection. For an uncertain intersection of acceptance r, let A be the affected blocks (some local positive-mass mask loses a bit). All unaffected blocks retain their distributions and independence from the affected blocks. The affected blocks must share the same acceptance coin. Form their Cartesian joint law Q and update it by (1-r)Q + r T_M Q; this is one joint block. Splitting out newly constant coordinates is exact. Merging only affected blocks is sufficient, but may leave redundant correlations or larger blocks than the minimal independent partition. For example a common fair removal of two deterministic bits yields only 00 and 11, not independent fair marginals; the latter incurs TV 1/2.

With k_j atoms in each block, the representation stores sum_j k_j probability cells for prod_j k_j implicit positive-mass supports. For disjoint groups removed by independent fair events with a permanent anchor, one two-cell factor per group suffices. All probabilities are Fraction values; bit complexity and temporary allocations depend on history and are not bounded by cell count alone.

## Predictive queries

For block j, form the polynomial whose coefficient at d is P(|S_j|=d). Convolve the cardinality polynomials of the other blocks to obtain P(C_{-j}=c). Then the exact role report for bit i in block j is

    E[1[i in S]/|S|] = sum_{s containing i} Q_j(s) sum_c P(C_{-j}=c)/(|s|+c).

Prefix/suffix convolutions share work. This computes role probabilities without enumerating the product support space. The exact rational implementation has no numerical rounding term; it does not bound the cost of arbitrary-precision arithmetic.

## Certified conversion and selection

A monotone heap enumerates the largest Cartesian product atoms. Sorted nonincreasing local weights imply every child in the index lattice has weight at most its parent. Start at the maximal tuple, visit one-coordinate increments, and deduplicate the index tuples. Any unvisited tuple is reachable through a frontier tuple of at least equal weight. Thus the popped atoms are in nonincreasing mass order. Stop when the retained mass reaches 1-tau; renormalizing gives TV exactly tau. For cap K and b nonconstant blocks, the frontier/seen structures can contain O(K b) tuples (each tuple has b indices). This is not a hard total-memory cap.

The controller prioritizes exact block updates under block-expansion and total-cell caps. An unsupported intersection, uncertain replacement/reset, or expensive merge uses a sparse fallback. For pre-conversion tail t and post-update truncation tail u, a previous error B gives new error at most c(B+t)+u, with c=1-r for replacement/reset and c=1 for intersection. The runtime uses the exact rational bound. Half of available slack is reserved for post-update compression; this conservative heuristic may reject feasible alternatives. Sparse-to-product refactorization is attempted for small sparse laws with a common guaranteed bit: check the product of singleton marginals at every positive atom and the expected number of atoms. It makes no independence assumption based solely on pairwise tests. A certain replacement/reset restores an exact point distribution with zero error. Refusal leaves state, bound, route counters and turn unchanged.

The controller is block-first, not a globally optimal cost planner. The representation family lacks mixture-of-products, general factor graphs with overlapping scopes, and a guaranteed efficient method to split nonconstant blocks. Exact sparse inference is the fallback for histories without a guaranteed bit. The cap limits retained cells or a local joint expansion, not whole-process RSS or bit complexity. Failure under this controller is not an impossibility theorem for other representations.

## Reproduce

From state13/ with Python 3.10+ (stdlib only):

    python -m unittest -v test_hybrid
    python benchmark.py > benchmark_receipt.json

The benchmark uses exact rational enumerated references up to 4096/8192 supports and stops before committing an oversized reference. Structured workloads at 8/12/16/32/64 bits use disjoint groups of size 1/2/4 and a permanent anchor. Mixed workloads at 8/12/16/32 bits use four fixed roots, 128 events, quarter-step acceptance and a 1% certificate budget. The reference validates every completed mixed update; no extrapolated reference runtime is reported when capped. Timings are descriptive single-process observations, and tracemalloc measures traced Python allocations rather than RSS. No model runtime or real authority data is involved.
