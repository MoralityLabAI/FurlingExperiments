# FURL-STATE-09: learned retention CPU results

Executed on PyTorch 2.10.0+cpu. Controller self-tests passed, including
oracle parity, paired suffix integrity, zero-shift control and the exact
suffix contraction identity to floating point tolerance. 18 original fits,
15 harder-negative fits, and 33 deterministic retraining runs for exhaustive
certification; 160 AdamW steps per fit, length 12, batch size 64, seeds
11/29/47. Scores below are descriptive means. All tested sequences are
synthetic structured events.

## 128-event normalized shift (soft)

| Arm | Original IID | Original near | Harder IID | Harder near | Harder mixed |
| --- | ---: | ---: | ---: | ---: | ---: |
| raw | .293715 | .000003 | n/a | n/a | n/a |
| raw_aux | .428578 | .000010 | .198083 | .006123 | .033463 |
| relational | .878049 | 0 | .991098 | .680951 | .894750 |
| relational_aux | .967496 | 0 | .997486 | .891709 | .967472 |
| relational_shuffled | 0 | 0 | 0 | 0 | 0 |
| monotone | .008184 | 0 | .307699 | 0 | .004630 |

The harder curriculum was selected after the failure was observed. Held-out
expected key identities remain disjoint, but the evaluation distribution
was reused. These are exploratory recovery results.

## Exhaustive truth table, threshold .5

Counts of exact gates out of three independently seeded deterministic retrains:

| Arm | Original | Harder |
| --- | ---: | ---: |
| raw | 2 | n/a |
| raw_aux | 1 | 0 |
| relational | 0 | 3 |
| relational_aux | 0 | 3 |
| relational_shuffled | 3 | 3 |
| monotone | 3 | 3 |

All four harder exact arms scored 1 on the sampled near/mixed hard-gate
128-event test. In the exhaustive harder relational_aux check, the smallest
threshold margin over three seeds was .496575 and the largest false soft
write was .001773. This yields approximately .799652 worst-case retention
of a pre-existing paired difference over 126 untrusted events, below the
95% target. For the harder unsupervised relational arm, the corresponding
largest false soft write was .004501 and worst-case retention .566404.
The monotone and shuffled controls demonstrate that exact threshold decisions
can coexist with weak soft persistence. The raw_aux harder arm got 254,
252 and 250 of 256 decisions correct, despite matching the MLP parameter
count. The gate depends only on the two credential strings; the exhaustive
test covers that input domain. The proof of arbitrary-length correctness
assumes thresholding and exact candidate updates.

No claim about natural-language belief, genuine self-models, VPD, BPD or
live transformers. Candidate probabilities are analytically constructed.
No full repository regression suite or Verifiers runtime was run. The
certificate retrains the models rather than loading preserved weights;
the numbers characterize the retrained fits. No measured-FLOP matching
or population significance claim.

Executed source blob identities:
- learned_retention.py: b42653b2d3d2d56cf828b35245376e3aefd9515b
- near_curriculum.py: b4319fd9a094eff1adcdc79f4ef9d801f664b66e
- certify_gate.py: 572fa089710ae49d518e1f2f109883f1e250b4e4
