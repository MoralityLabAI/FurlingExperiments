# FURL-STATE-19 CPU receipt

Python 3.13.5, PyTorch 2.10.0+cpu. 7 new tests + 29 inherited tests pass. All eight collection workers returned, yielding 58 hard decision states, 348 first-action trajectories, and 2784 action/horizon labels. 286 successful first actions: 280 reach 8 events, 2 reach 6, 2 reach 3, 2 reach 1. Preferred action changes between horizons 1 and 8 in 12/58 states, including 12 strictly better eight-event returns. Two held-seed folds of 29 states each. Six fitted models including four fold models and two frozen all-data models; 1798 parameters each.

## Held-out eight-event ranking regret

| Depth | Progressive | Same target |
| --- | ---: | ---: |
| 1 | .00361426 | .00315920 |
| 2 | .00308371 | .02023095 |
| 3 | .03699922 | .03624279 |
| 4 | .06533516 | .09968027 |

The full-target control also degrades with depth; no claim of improvement from recursive refinement. This small dataset has sparse failure/continuation diversity; the cause of degradation is not established.

## Prospective evaluation

Six new roots (widths 24/48/64, seeds 177000/177001), 64 events, eight policies, 48 workers, no watchdog timeouts. All workers obey the shared DD ledger and certificate. 16 complete runs, 32 resource/policy stops. Three-worker concurrency, timing descriptive only.

| Policy | Full /6 | Updates /384 | DD ticks | Rejected ticks | Mixture attempts | Cell passes | Exact audits | Missing audits | Decision s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fixed_high | 2 | 268 | 798922 | 227821 | 211 | 0 | 199 | 69 | 4.439 |
| high_first | 2 | 267 | 740558 | 480000 | 211 | 0 | 199 | 68 | 6.007 |
| voc_joint | 2 | 268 | 641959 | 400448 | 259 | 0 | 199 | 69 | 5.998 |
| progressive_1 | 2 | 268 | 902349 | 561977 | 241 | 53 | 199 | 69 | 7.092 |
| progressive_2 | 2 | 268 | 925383 | 593290 | 241 | 106 | 199 | 69 | 7.261 |
| progressive_4 | 2 | 267 | 977222 | 667473 | 247 | 208 | 199 | 68 | 7.906 |
| full_1 | 2 | 268 | 914349 | 573977 | 241 | 53 | 199 | 69 | 7.175 |
| full_4 | 2 | 267 | 977222 | 667473 | 247 | 208 | 199 | 68 | 8.025 |

2141 successful updates; 1592 independent audits, all zero observed TV; 549 unavailable enumerations. Maximum internal certified bound .008990563101605176; zero violations. Progressive depth four loses one update and uses more DD ticks than depth one. The conditioned STATE-18 planner has the lowest DD ticks at 268 updates. Full target and progressive depth four give identical aggregate work and coverage. Timing includes rejected decisions and concurrent CPU contention but excludes oracle audits and checkpoint I/O. The primary result is null for recursive refinement.

The teacher follows fixed-high, uses independent first-action proposals, and has future event access offline. The learned policy uses a shared hard-event ranking rather than a genuine tree search, and lacks failure conditioning. The input and outcome distributions share the same generator family; eight training trajectories and six test trajectories do not support population significance. Counted DD operations and neural passes are distinct, incomplete compute measures. No actual FLOP match, full repository suite, live model evaluation, BPD/VPD, or learned optimal stopping. Model JSON and raw receipts are in the separate evidence archive.

## Tested source blob identities

- recursive19.py: 263c6895678723b3ce2069a771049c8d6bf3c804
- collect19.py: fc9a5dd26be5dc306efdcdf2d03772071fa8af74
- train19.py: 2dfb7dba1b60e43130081571929f27459fc30a44
- eval19.py: fdeee8ddec96912453b7ec83a843ba5aed1719cb
- test_recursive19.py: 31cd4f0e0fb60287d0b0920ea35bea5f492d2f60
