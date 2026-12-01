# FURL-STATE-23: certificate-gated approximate skipping and repeated-kernel coalescing

## Exact local error

Let T be any deterministic idempotent map on a finite state space, and let K_r=(1-r)I+rT for r in [0,1]. For a law q, T moves all mass on non-fixed states to fixed states and leaves all fixed states unchanged. Consequently the negative part of qK_r-q is exactly r times q restricted to the non-fixed states, and its positive part has the same mass. Thus TV(qK_r,q)=r q({s:T(s)!=s}). Replacement, reset, and the Furling intersection-with-empty-result-retention map are idempotent. For intersection with mask M, the exact change mass is 1-P_q(S intersect M empty)-P_q(S subset M), since the two latter events are disjoint on nonempty supports. For replacement it is 1-P_q(S=M); reset uses M=full.

If TV(mu,q)<=B, contraction and the triangle inequality give TV(mu K_r,q)<=c B+r q(change), with c=1-r for replacement/reset and c=1 for intersection. This certifies skipping the update while advancing the logical turn. A half-budget reserve policy allows nonzero skips only when the resulting certificate is at most epsilon/2; exact identities can use the full budget. Neither policy uses learned estimates to authorize skips.

## Exact fusion of repeated kernels

Idempotence gives K_r K_s = K_{1-(1-r)(1-s)}. For consecutive identical maps, r_eff=1-product_i(1-r_i). If a run starts with represented law q and certificate B_0, its entire pending skip run therefore has certificate c_eff B_0+r_eff q(change). In particular for repeated intersection with change mass below epsilon-B_0, arbitrary repetition never exhausts that error allowance, though a per-event triangle bound eventually does. When the next same-map event would exceed the policy's threshold, execute the fused event from q with the original anchor certificate B_0. Exact materialization removes the skipped-run error; any approximation produced by the underlying update receives its normal certificate. This reasoning is valid for the stated fixed maps, not for arbitrary changing masks.

## Runtime

Controller owns its state and its private pending-run provenance. Underlying representations must not be mutated externally while a pending run is cached. A pending record stores canonical map, effective acceptance, anchor certificate, exact change mass and count. Reset is canonically replacement by full. On the same map reuse only this internally acquired probability proof; different maps or excessive effective-rate denominator length discard the opportunity to coalesce and proceed using the current certificate. The cache growth guard is 4096 denominator bits. Every attempted probability probe charges the separate STATE-22 read ledger; a capped probe cannot authorize a skip. A zero-rate event needs no probe. The fixed-high execution fallback is common across all policies. If an update fails, the prior state and pending record remain, but attempted diagnostic and DD work are charged. When a fused update commits, advance the logical turn by exactly one because the previous skipped turns were already reported. No deferred external side effects are part of this synthetic environment.

The proof applies to the current predictive law and certificate. It does not establish superiority of the full policy: skipping may consume error slack that a later operation requires. The reserve policy is a fixed heuristic, not a learned optimal allocation. The implementation only coalesces contiguous identical maps, and does not exploit commuting distinct maps. DD operation counts, diagnostic read visits, mixture attempts and elapsed time are separate measures rather than a total-work equivalence.

## Reproduction

In the existing state13 directory with the STATE-13--22 dependencies and archived model JSONs required by inherited tests:

    python -m unittest -q test_skip23 test_probe22 test_refine21 test_meta20 test_recursive19 test_voc18 test_resource17 test_weighted_dd test_hybrid16
    for i in $(seq 0 14); do python benchmark23.py group "$i"; done

The evidence archive includes the executable dependencies, prior models needed by the tests, source, all 90 per-policy/root receipts and the test log. The ordinary six roots are fresh 48-event stress/paired histories. The targeted nine roots are 24-event repeat, flush and alternating-mask cases at widths 24/48/64, starting from exact 4096-support DD laws. All policies receive identical prebuilt laws and per-root DD allowances; the cost of constructing these laws is excluded from the targeted suffix experiment. Audits enumerate at most 4096 supports. The benchmark launches at most three worker processes with an 18-second watchdog. It is a CPU synthetic experiment, not a live transformer integration.
