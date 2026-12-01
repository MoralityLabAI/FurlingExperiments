# FURL-STATE-11 CPU receipts

PyTorch 2.10.0+cpu, one Torch thread, seeds 11/29/47.

## Compositional candidate

Nine fits, 400 AdamW steps, 128 sampled width-four transitions per step.
661 training rows; 14 complementary conflicts withheld. Parameter count
289 in each arm. Exact transition accuracy (three-seed mean):

| Arm | Width 4 (675) | Width 6 (11907) | Width 8 (195075) |
| --- | ---: | ---: | ---: |
| Local | .866667 | .831864 | .809663 |
| Count | 1 | 1 | .915561 |
| Exists | 1 | 1 | 1 |

Count and existence heads each pass every withheld conflict, all seeds.
Existence head passes every width-eight transition, including all 6050
conflicts. Exact local signature audit: 21/21 for each saved existence
model; minimum signed logit margins 5.16919/5.03797/4.86291. The certificate
relies on exact structural overlap features and hard decisions.
Integer Mobius roundtrips passed at widths 1/4/6/8/12. Direct query aggregation
checked through width 8; full rational coordinate reports checked at width 4.

## Learned acceptance

Six fits, 400 steps, 256 samples per step, observation counts 1..8.
Three-seed posterior MSE, relative to known generating posterior:

| Count | Raw | Structured | MLE | Constant .4 |
| --- | ---: | ---: | ---: | ---: |
| 0 | .00004508 | .00013556 | .01000000 | 0 |
| 1..8 | .00066252 | .00005197 | .04562566 | .01768538 |
| 9..32 | .00455197 | .00000853 | .00268598 | .03180994 |
| 33..128 | .01330582 | .0000008981 | .00022004 | .03744132 |

Pseudocounts: (1.98599,2.74843), (1.92341,2.94467), (1.94296,2.89247).
Structured estimator contains the true Beta(2,3) generative model; transfer
under model misspecification remains open. The zero-observation test favors
the constant oracle-prior control and raw MLP over the fitted structured mean.

## Integrated trajectories

27 width/length/seed conditions x 64 roots = 1728 seed-level trajectory runs
with ten scoring variants each. The 576 test streams are shared across seeds.
Width 8, length 128: mean exact occupancy (>1e-12) 56.159, peak 134.

| Variant | Final state TV | Role score | Mean capped TV bound |
| --- | ---: | ---: | ---: |
| Oracle | 0 | 1 | 0 |
| Raw | .13234469 | .99793237 | 1 |
| Structured | .00156705 | .99999955 | .07226133 |
| MLE | .03566668 | .99973910 | .98706243 |
| Constant | .24075177 | .99356394 | 1 |
| Top 1 | .56181060 | .94295161 | 1 |
| Top 4 | .14127955 | .99734463 | 1 |
| Top 8 | .04937656 | .99964176 | .91083102 |
| Top 16 | .00840774 | .99998750 | .16168191 |
| Top 32 | .00038478 | .99999994 | .00659227 |

All timestep TV bound assertions passed (1e-9 numerical tolerance).
All candidate maps match the oracle. Top-k ablations use oracle acceptance;
learned acceptance ablations retain dense state. Occupancy counts use a
numerical threshold and do not equal exact mathematical support size.
No sparse memory or FLOP benchmark. The sample means are descriptive;
training/test generators and overlap predicate are synthetic structural
assumptions. No live LLM, BPD, VPD, SAE, Verifiers runtime or full repository
suite was run. Actual fitted weights and receipts are retained in local archive.

Tested source Git blob identities:
- compositional.py 76370c841ce1c79e279c51d9b7be4bb74b7bd399
- certificate.py aeadb0aaf2990891768d7079a8517424e1b6015f
- uncertainty.py b6b3b290b1ef0efc5dc7be28a8e88dca5b3e993c
- stream.py baf5755a8c7fea86c10c87040ab77247067452d2
