# STATE-12 CPU receipt

Python 3.13.5, standard library. Seven focused unittest tests passed,
including 960 exact-Fraction comparisons for sparse state bounds and
product-role-report comparisons at widths 2 through 8. 48 benchmark histories;
all 48 adaptive and unpruned reference paths complete. 33/48 no-contraction
paths complete; all 15 failures are reported in the local receipt. 26,419 audited
completed adaptive/no-contraction updates. Max observed adaptive-reference
TV .009997069836; max adaptive certificate .009999958605; max final reference
rounding certificate 4.1473e-10. Budget floor(D/100)/D, cap 2048.

512-event balanced regime (three-root mean occupancy, summed wall time):

| Width | Ref mean | Adaptive mean | Ref seconds | Adaptive seconds |
| --- | --- | --- | --- | --- |
| 12 | 28.37 | 10.53 | .0695 | .0355 |
| 16 | 40.96 | 13.55 | .0902 | .0405 |
| 24 | 67.07 | 17.06 | .1648 | .0558 |
| 32 | 93.59 | 20.54 | .2099 | .0602 |

512-event intersection-heavy regime with periodic certain reset:

| Width | Ref mean | Adaptive mean | Ref seconds | Adaptive seconds |
| --- | --- | --- | --- | --- |
| 12 | 30.06 | 22.09 | .0629 | .0602 |
| 16 | 36.58 | 26.52 | .0766 | .0743 |
| 24 | 51.37 | 35.45 | .1057 | .0988 |
| 32 | 53.71 | 37.98 | .1138 | .0990 |

Seed-0 128-event width-32 balanced traced allocation peak 39676 bytes
reference vs 21188 adaptive. Intersection-heavy width 32: 325440 vs 180184.
At intersection-heavy widths 12 and 24, adaptive peak allocation was higher
than reference despite lower mean occupancy. Allocations include temporary
sorting/rounding data structures; these are not RSS measurements.

Worst-case anchored independent-removal test: cap 2048, width 12 completes 11
removals, widths 16/24/32 reject removal 12 transactionally (conservative
selector requires 4056 supports). At the full length the theoretical minimum
TV for K=2048 is 0, .9375, .999755859375, .9999990463256836 respectively.
The separate exact product runtime handles 32 roles and 2^31 support masks
using 32 rational probabilities, querying all role probabilities in .0463 s.
It rejects unsupported nontrivial events. Exact query time is not a matched
full-distribution benchmark; general updates can induce correlations.

The initial benchmark attempt timed out and produced no usable receipt. The
final sweep uses a smaller fixed root count and periodic certain resets for
the intersection-heavy regime. Timings are single-process observations and
not robust performance claims; the reference is unpruned sparse, not dense.
No live LLM, learned authority, BPD/VPD, Verifiers runtime, or full repository
suite was run.

Source blob identities:
- sparse_memory.py: 97d6597b1295f0d2e34e550296d76506bc1a8270
- test_sparse_memory.py: 656ca936263e3ae5b28bcc410419bb8f8e49ab22
- benchmark.py: 4dac7c2b5213ddfb39cf754711e23d0ccf589517
- factorized.py: 81a2156584c3fb98f7a78e3f91b246d5749cfdb7
