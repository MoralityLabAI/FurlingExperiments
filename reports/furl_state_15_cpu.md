# FURL-STATE-15 CPU receipt

Python 3.13.5, sklearn 1.8.0. Final focused suite: seven router tests and nine
STATE-14 regression tests passed. 720 training states, 2160 action-cost labels,
30 training histories. Three depth-six regressors share the same training
rows and produce identical routing decisions on the first evaluation. All
three complete 1728/1728 audited updates with zero observed TV. Saved JSON
trees and per-history receipts are in the evidence archive.

## Initial and retry-matched evaluation

18 histories (widths 12/32/48, 96 events). All route arms have the same retained
caps and error budget. Initial single-route completion: hybrid 16/18, adaptive
18/18, branch 3/18. All learned and planning arms complete 18/18. Retry controls
were added after initial results and complete 18/18 as well.

| Retry-capable arm | Completed | Proxy cost | Mean retained cells | Update s | Max TV |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed hybrid | 18 | 10723.906 | 134.245 | 2.132 | .00716744 |
| Fixed adaptive | 18 | 6283.385 | 39.085 | .889 | 0 |
| Fixed branch | 18 | 23796.042 | 320.875 | 7.694 | .00970459 |
| Greedy | 18 | 4927.969 | 39.056 | 2.464 | 0 |
| Two-step hindsight | 18 | 4906.885 | 38.874 | 9.539 | 0 |
| Learned seed 11 | 18 | 5480 | 43.805 | .952 | 0 |

Learned seed 11 chooses hybrid 1157 times, adaptive 571 times, branch zero;
no execution retries needed. Its proxy cost is 12.8% lower than fixed adaptive,
but retained occupancy is higher and wall time slightly longer. Greedy and
hindsight both achieve lower proxy cost. Planning timings include redundant
re-execution of the selected proposal. Retry controls run separately and
timing is descriptive, not a controlled speedup estimate.

## Frozen-policy stress

Nine fresh 128-event histories, widths 24/48/64, longer correlated bursts
without periodic forced reset. All routes keep the same caps as training.

| Arm | Complete /9 | Successful updates | Exact audits | Missing audits | Max audited TV |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed hybrid + fallback | 2 | 508 | 490 | 18 | .00787792 |
| Fixed adaptive + fallback | 2 | 478 | 460 | 18 | .00303949 |
| Fixed branch + fallback | 0 | 275 | 275 | 0 | .00968978 |
| Learned seed 11 | 2 | 478 | 460 | 18 | 0 |
| Greedy | 2 | 478 | 460 | 18 | .00303949 |
| Two-step hindsight | 2 | 478 | 460 | 18 | .00303949 |

The stress set exposes a failure shared by the available routes, not proof
that no alternative representation can fit. All 20274 completed independent
oracle audits across the initial, retry and stress sweeps satisfy their
bounds. Ninety successful stress updates across arms lack independent explicit
audits due to enumeration caps; their internal rational certificates remain
checked. No process RSS enforcement. No live transformer, actual BPD/VPD,
Verifiers runtime or full repository suite. The learned selector optimizes a
hand-designed proxy and does not establish a real compute improvement.

Executed source Git blob identities (safe fixed-order branch was added after
initial benchmark; other policy behavior unchanged):
- routing.py 7f2f0b088f8e55894d7704da890a65dd64b8337a
- benchmark15.py 16476d7599b422a2fa9db2bb809cb59ced4fdf59
- followup15.py d92e185296d9162926a019e924ba4ed8083d051e
- test_routing.py 405e25dde39793661e3047fa1feed696026c9f36
