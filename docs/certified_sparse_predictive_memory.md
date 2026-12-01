# STATE-12: certified sparse and factored predictive memory

## Exact integer certificate

For a support distribution p, each accepted event uses a deterministic map
T with the STATE-10 empty-intersection retention rule. Rates are r=j/Q,
Q=1024. The oracle K=(1-r)I+rT. In replace/reset, all rows of T coincide,
so TV(pK,qK)=(1-r)TV(p,q). Intersection is nonexpansive by stochasticity.
The upper bound B' = c B + tau + eta accounts for contraction, omitted
probability mass tau, and renormalization rounding eta. This is a bound
on the deviation from the exact rational oracle, starting from the same
full support. Inputs are exact dyadic rates; rate-estimation errors are
outside this runtime certificate (add their absolute errors as in STATE-10).

Use D=2^40 integer mass units, and integer numerator weights with denominator
D*Q during propagation. Sort nonzero candidate weights by descending mass,
then support mask. Choose the smallest prefix meeting the conservative
reserve ceil(D*tau)+k <= remaining integer error budget, with k retained
supports; otherwise try all supports. Largest-remainder rounding converts
renormalized mass back to integer units summing to D. Rounding TV in units
of 1/D is bounded by ceil(sum |new_mass_i*retained_weight - raw_i*D| /
(2*retained_weight)). Upward-round every certificate contribution and
clamp at D. If the selected prefix exceeds the capacity or the bound exceeds
the budget, reject the event transactionally. This conservative selector
can reject an otherwise feasible update; it does not prove impossibility
of every other approximation. Pre-truncation occupancy can reach twice the
previous retained count. Capacity caps retained support, not total process
memory or temporary allocations. Exact arithmetic avoids floating-point
undercertification; displayed decimal receipts are approximate.

Sorting and integer rounding require O(K log K) operations per update for
K retained supports; support masks use O(n) bits. This bound ignores integer
bit complexity. Python memory and timing are measured, not extrapolated to
native kernels.

## Sparse lower bound and exact product family

An anchor bit is always present. Intersect successively with the complement
of each other singleton, each accepted independently with rate 1/2. Empty
intersections cannot occur. The exact support distribution is uniform on
2^(n-1) masks. For any K-supported approximation, its TV error is at least
max(0,1-K/2^(n-1)), by taking the event consisting of omitted supports;
renormalized uniform mass on any K supports attains the bound. This proves a
worst-case exponential limitation of explicitly enumerated support maps.

The independent-removal subfamily remains an exact product of Bernoulli
memberships with anchor probability one. A singleton removal of acceptance r
updates just its membership probability p_i to (1-r)p_i, even for repeated
independent removals. A certain reset restores all probabilities to one.
The exact role report is p_i E[1/(1+sum_{j!=i} X_j)], evaluated using an exact
Poisson-binomial polynomial convolution. The implementation uses O(n)
stored rational probabilities and O(n^3) rational arithmetic operations for
all role reports; bit complexity grows with history length. Any unsupported
nontrivial event fails closed. This representation does not extend to
arbitrary correlated replacements or multi-bit intersections. A future
factor-graph/decision-diagram gym should exploit low-width dependency structure
while retaining a certified sparse fallback and explicit resource refusal.

## Benchmark protocol

Python stdlib only. Run from state12/:

    python -m unittest -v test_sparse_memory
    python benchmark.py --roots 3 > benchmark_receipt.json
    python factorized.py > factorized_receipt.json

The initial unconstrained intersection-heavy sweep timed out; completed
benchmark uses periodic certain resets at 12-event boundaries in that regime,
three fixed roots, 128/512 events, widths 12/16/24/32, 2048 retained supports
and 1% budget. Unpruned reference uses the same integer grid, a 4096 cap,
no deliberate pruning, and its own independent rounding certificate. Compare
every completed adaptive update against it using exact integer inequalities.
No contraction control uses the same conservative local selection but never
credits contraction. Separate tracemalloc runs (seed 0, length 128) measure
Python allocations; these exclude process RSS. Timings exclude the extra
trace/audit passes and are descriptive single-process observations.

These are fictional public-state transitions, not a live model or claims
about inner identity. No BPD/VPD/SAE, Verifiers runtime, or repository-wide
regression tests are performed here.
