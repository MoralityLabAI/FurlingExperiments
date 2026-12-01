# FURL-STATE-18 CPU receipt

Python 3.13.5. Eight new tests and 21 STATE-16/17 regression tests pass. Six training histories provide 33 hard-state outcome vectors (198 action labels); 157 successes, 41 failures, one all-action failure. Continuation labels: 156 of 157 successful actions complete both subsequent fixed-high events; one completes one. Root 174001 at width 32 supplies no sampled hard states. The frozen empirical model is small; long-horizon learning remains underdetermined.

## Held-out calibration (two seed-block folds)

| Metric | Prior/control | Local/conditioned |
| --- | ---: | ---: |
| Success Brier (198 labels) | .17474180 | .13763825 |
| Tick MAE | 5447.0311 | 3467.6562 |
| Remaining-action success Brier given failure (205 correlated labels) | .30929339 | .27411815 |

These are grouped descriptive diagnostics on the training corpus, not independent estimates with confidence intervals. Failure evidence includes the reason category and charged ticks.

## Frozen fresh-root benchmark

Six histories (24/48/64 roles, seeds 175000/175001, 64 events). Six policies, same STATE-17 tiers, 120000 counted DD ticks per event, 1500000 per episode, up to six mixture attempts per event, 1% TV certificate. All 36 watchdog workers returned (12 complete, 24 stops, zero timeouts).

| Policy | Complete /6 | Updates /384 | DD ticks | Failed ticks | Mixture attempts | Exact audits | Missing audits | Decision s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed high | 2 | 260 | 933511 | 236958 | 228 | 240 | 20 | 4.624 |
| Escalate | 2 | 255 | 1385201 | 1171031 | 228 | 240 | 15 | 11.184 |
| STATE-17 learned | 2 | 261 | 871443 | 512431 | 228 | 240 | 21 | 6.482 |
| Myopic | 2 | 259 | 567803 | 290471 | 266 | 238 | 21 | 5.000 |
| Joint conditioned | 2 | 260 | 686514 | 353338 | 269 | 240 | 20 | 5.800 |
| Unconditioned | 2 | 260 | 798655 | 465479 | 269 | 240 | 20 | 6.688 |

Joint matches fixed high and unconditioned per-root successful update counts. It uses 26.46% fewer DD ticks than fixed high, 14.04% fewer than unconditioned, but more mixture attempts than fixed high and higher decision wall time. STATE-17 learned completes one extra update, so its coverage is not identical. Myopic uses less work at one fewer update than joint. Across 1555 successful updates, 1438 independent enumerated audits pass, 117 unavailable. Every successful update meets the internal rational certificate. Max observed TV .00868964690 and max bound .00881213091 across all policies; no certificate violations. Timing excludes offline reference auditing and checkpoint writes, includes planner overhead and all rejected runtime proposals. The watchdog includes both. Work counters exclude substantial actual computation and cannot establish overall speedup.

## Retrospective stop audit

Eight predicted stops (four joint, four myopic) reconstructed with identical charged work. Independently try all unattempted legal actions at the remaining budget; these attempts are separate offline diagnostic costs. Zero of four joint stops has a feasible retry; one of four myopic stops has feasible retries (width 48, seed 175000, event 48, both H/direct and H/cluster, 14502 ticks each). Joint reaches event 49 on that history. This is a local retrospective comparison, not a universal certificate of optimal stopping; choice of earlier representations may change future feasibility. No tuning after stop audit.

The model uses only 33 sampled decision states, with little variation in continuation labels. The price function and failure-likelihood weights are manually specified. Training and test roots share the stress family. No full repository suite, process memory enforcement, live transformer, actual BPD/VPD, or learned global value function.
