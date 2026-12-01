# FURL-STATE-24: commuting-kernel deferral and selective materialization

## Algebra and certificate

Let T_M act on nonempty supports by intersection with M, retaining the
original support when the intersection is empty. Let K_(M,r)=(1-r)I+rT_M.
For a single mask idempotence permits STATE-23's exact rate fusion.

For distinct pending masks M_1,...,M_k, require the represented law q to
satisfy P_q(S intersects the intersection of all M_i)=1. This is a sufficient
common-hit condition, not a necessary condition for commutation. On every
support in q, and every descendant under the pending maps, the fallback
branch is then unreachable. All pending maps commute on that reachable
subspace; the product of accepted maps is intersection with the accepted
masks. Group repeated applications of each mask into rate r_i =
1-product(1-r) over its occurrences. Acceptance draws are independent as
specified by the kernel model. No commutation of the true law is assumed.

Couple the pending product with the initial q. A union bound on the
probability of changing the initial support gives

    D <= sum_i r_i [1-P_q(S misses M_i)-P_q(S subset M_i)].

For a common-hit group, the miss probabilities vanish. A tighter movement
bound comes from the distribution W of the intersection of accepted masks
(including the full mask for no acceptance):

    D_joint = 1 - sum_m W(m) P_q(S subset m).

This equals the probability that the coupled final support differs from the
initial support, hence upper-bounds TV. It need not equal TV for multiple
maps, since moved mass can cancel. Compute W by dynamic programming,
merging equal masks; at most 2^k entries. The single-map case uses STATE-23's
exact local error including the miss branch.

Maintain the invariant TV(mu, q K_pending)<=B_anchor for the true current
law mu. Its published approximation bound is B_anchor+D. Adding a real
intersection event is nonexpansive in TV; common-hit commutation on q
justifies its incorporation in the grouped product. If a certificate fails,
ordinary execution from q with the published bound remains valid; a
successful ordinary update discards the optimization provenance.

## Selective materialization

Choose the pending mask with largest effective rate times its change mass
(tie-break by integer mask). Execute that one combined kernel from q,
charging all work against the current event ledger. Give it only
epsilon-B_anchor as its local approximation allowance. If it returns
q' with local error e, commutation on the original q and nonexpansiveness
imply TV(mu, q' K_rest)<=B_anchor+e. Recheck the common-hit condition on q'
for the remaining maps, recompute their movement bound D_rest, and commit
only if B_anchor+e+D_rest<=epsilon. The newly materialized state advances
the logical turn once, regardless of how many prior turns it represents.
Rejected conversions do not mutate the prior law or pending metadata;
their DD ticks, mixture attempts and reads remain charged. The fallback
uses the same event ledger. A zero-rate event is an exact identity and
preserves pending provenance. Replacement/reset use the local skip and
ordinary execution paths, not multi-map fusion.

The implementation holds at most four masks, effective rate denominators
of at most 4096 bits, and 64 cached exact mask-query results tied to its
owned unchanged representation. Exact Fraction queries traverse weighted
DD nodes or mixture factor cells; no floating-point prediction can
authorize deferral. Use the union bound first and compute joint movement
if needed. This is a greedy selective-materialization heuristic, not a
globally optimal planner. A failed common-hit check does not prove that
every possible map order is inequivalent. E.g., from S={1,2}, intersecting
with {1} then {2} leaves {1}, whereas the reverse leaves {2}.

## Reproduce

Run beside prior state13 scripts and archived model files required for
inherited tests, Python 3.13.5:

    python -m unittest -q test_group24 test_skip23 test_probe22 test_refine21 test_meta20 test_recursive19 test_voc18 test_resource17 test_weighted_dd test_hybrid16
    for i in $(seq 0 23); do
      for p in fixed_high lazy union selective; do
        python benchmark24.py "$i" "$p"
      done
    done

The 24 roots include all 15 STATE-23 fixtures plus nine new structured
roots: three disjoint triple-mask, three overlapping-mask and three
incompatible-mask histories. The latter deliberately exercise the
fallback, not successful commutation. All targeted fixtures start with
4096 explicit supports; construction cost is excluded equally across
policies. Three-worker CPU execution; completed runs retain receipts
including resource stops. The oracle is capped at 4096 supports and
missing audits are reported separately. Diagnostic reads and DD ticks
are different resource units. No real model, learned router, BPD/VPD,
process-memory enforcement or repository-wide CI was run.
