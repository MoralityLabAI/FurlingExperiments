# FURL-STATE-10 CPU evidence

PyTorch 2.10.0+cpu. Exact rational rank certificate: 64 rows, 15 columns,
rank 15, simplex affine dimension 14. Oracle shape, stochastic rows,
observability counterexample and matched suffix self-tests passed. All 50
empty intersections are covered by the 675 local transition rows.

## Joint learning, 12 fits

Four arms x three seeds, 240 AdamW steps, 32 sequences per batch, 12 events.
Each arm has 1,984 parameters. All twelve thresholded gates pass 256/256.
Candidate truth table (675), intersection rows (225), empty intersections (50):

| Arm | Candidate correct (seeds 11/29/47) | Intersection | Conflict |
| --- | --- | --- | --- |
| marginal | 403/401/401 | 118/116/116 | 10/9/8 |
| state | 618/619/619 | 168/169/169 | 0/0/0 |
| joint_aux | 641/635/642 | 191/191/195 | 17/16/20 |
| shuffled_aux | 569/581/565 | 137/142/135 | 14/7/5 |

Near OOD 128-event metrics (three-seed means):

| Arm | Soft paired shift | Hard paired shift | Soft stream marginal score | Hard stream state TV |
| --- | ---: | ---: | ---: | ---: |
| marginal | .307584 | .092448 | .983796 | .469012 |
| state | .602917 | 1.000000 | .977934 | .077710 |
| joint_aux | .597322 | .934896 | .992103 | .056803 |
| shuffled_aux | .000243 | .897786 | .976970 | .112916 |

Hard oracle-candidate control yields exact state tracking for every arm on
near OOD 128-event streams; oracle-gate control equals hard learned-gate
results. Full-state supervision passes replacement-only paired persistence but
fails all 50 empty intersections. High marginal scores mask latent state error.

## Post-pilot repair, six additional fits

Flat and bit-factorized heads, three seeds each, 320 steps, same sequence
batch. Full-table local labels and 5x empty-intersection weight. Both heads
pass 256/256 gate decisions, 675/675 transitions, and 50/50 empty intersections
for every seed. Bit head uses 1,525 parameters versus 1,984 for flat. Minimum
candidate logit margin across seeds: flat .304378, bit 2.179027.

| Near OOD 128-event metric | Flat | Bit |
| --- | ---: | ---: |
| Soft paired shift | .81207762 | .83561587 |
| Hard paired shift | 1.00000000 | 1.00000000 |
| Soft stream marginal score | .99955718 | .99990582 |
| Soft stream state TV | .06040484 | .02865116 |
| Hard stream state TV | 0 | 0 |
| Mixed OOD hard stream state TV | 0 | 0 |

The exact certificate for hard decisions extends to arbitrary histories in the
specified finite domain, assuming externally supplied acceptance probabilities.
Soft retention still loses counterfactual differences. A high aggregate
score alone does not justify replacing the oracle.

The repair was selected after observing the failure and uses every local
transition label. No unseen-rule or real-model generalization is established.
The seed means are descriptive, no confidence intervals or measured-FLOP
matching. The live Verifiers runtime and full repository regression suite
were not run. No weights are retained; per-seed receipts and reproducible
sources are available in the local evidence archive.

Executed source Git blob identities:
- joint_state.py: 0c68d6de34c588a0a4d6d366f26ea74dd4189141
- exact_observability.py: 370768d869b38dc73ee1be0ff6f8b76d30fac458
- conflict_repair.py: a95433ca5a752aca140073cad847ccd83f305675
