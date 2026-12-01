# FURL-STATE-22 CPU evidence

Python 3.13.5, PyTorch 2.10.0+cpu. 10 new tests + 53 inherited STATE-16--21
focused/regression tests: 63/63 pass. 192 exact probability-query comparisons
(DD and mixture), including proof rejection at the read cap, no mutation,
contradiction fallback and inherited-bound contraction. 9 fitted correction
models, 1702 parameters each, 400 optimizer steps, seeds 11/29/47.

## Data and offline ranking

Archive states train/validation/test 60/30/40; fresh paired states 96/48/72.
All 130 archived states reconstruct with matching coarse features and prefix
lengths. New states: 216 (108 pairs), 1296 first-action proposals, 2592
three-event action/suffix paths, 1096 independent successful first-proposal
checks. 156 train states, 468 derived horizon rows. Only 6 of 36 fresh test
pairs have strictly positive coarse-feature alias regret lower bound, mean
.00000404634 across pairs; shared optimal actions or near-ties are common.

| Arm | Corrections | Archive validation | Archive test | Fresh validation | Fresh test |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen | 0 | .00034473 | .04035751 | .08330623 | .12495664 |
| Evidence | 1 | .00033470 | .00809919 | .00008124 | .00009332 |
| Evidence | 2 | .00027937 | .00234005 | .00008172 | .00008875 |
| Blind | 1 | .04237167 | .01233995 | .00008050 | .00009548 |
| Blind | 2 | .00027708 | .00244786 | .00008975 | .00009601 |
| Shuffled | 1 | .01161255 | .01729180 | .00006986 | .00008316 |
| Shuffled | 2 | .01800838 | .01297908 | .00008142 | .00008807 |

Three-seed means of first-choice regret; archive test is earlier known test
families. All learned arms improve substantially on fresh paired states;
no convincing information-acquisition-specific benefit relative to blind and
shuffled controls. Fitted arms have identical parameter counts and training
steps; acquired diagnostic costs are separate and the shuffled control is
an offline ablation, not a deployable policy.

## Frozen runtime

Six fresh roots at widths 24/48/64, 48 events, stress/paired families and
three episode DD budgets. 48 workers return before timeout, 32 complete and
16 resource/policy stops. Each policy completes 4/6 histories. Inference uses
seed 11, mixture states use the common frozen base scorer. Final rerun after
tightening the identity helper to recompute its proof internally:

| Policy | Updates | DD ticks | Read visits | Passes | Decision s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed high | 259 | 89639 | 0 | 0 | 1.337 |
| STATE-18 joint | 259 | 99278 | 0 | 0 | 1.641 |
| Frozen 1 | 259 | 128195 | 0 | 8 | 2.001 |
| Blind 2 | 258 | 128195 | 0 | 17 | 1.985 |
| Evidence 1 | 258 | 128195 | 4860 | 12 | 1.794 |
| Evidence 2 | 257 | 128195 | 7586 | 14 | 1.976 |
| Evidence + identity | 257 | 128195 | 7586 | 14 | 1.979 |
| Identity only + frozen | 259 | 128195 | 6336 | 8 | 1.894 |

2066 successful updates, 1784 independent enumerated audits, 282 unavailable.
All 1784 pass; maximum observed TV .006388190228404586, max certificate
.007568359375, no violation. No identity skips on these runtime roots. Fixed
high has strongest coverage at lowest DD work; additional diagnostics do not
improve this sample. Few hard DD decisions and three-worker concurrency
limit the comparison; timing is descriptive, not a controlled speed claim.

## Exact identity fixture

12 distinct initial laws (widths 24,48,64, four seeds), each 4096 supports.
Test three DD budgets 0/32/128 and two matched masks, 72 conditions. Exact
identity certifies all 36 unchanged-state conditions and none of 36 changing
conditions. Existing action set has a feasible proposal in 4/36 unchanged
conditions (all at 128 ticks) and none of 36 changing conditions. Thus 32
unchanged conditions are recovered despite every existing proposal rejecting.
Each exact skip matches the explicit oracle and advances the turn with zero
TV. Across 36 proofs, 1632 node reads and about .017 s probe/shortcut time.
Across 36 changing conditions, 1632 reads and about .020 s. Separate read
budget permits proof when DD work budget is exhausted, so this is a new
resource path, not a matched total compute advantage. Budget replicas are
correlated. No unsupported skip accepted.

No live model or repository-wide CI. The experiment is a public-state
computational gym. Exact identity route, rather than the learned acquisition
scorer, is the actionable improvement. Approximate identity skipping is
proved as a future extension in the theory note and not implemented here.

Model SHA256:
- models19.json 23a70a6d8e83c92f56222cac5871bc5032cbeb72cd37c091521d7379a7b3b359
- models22.json b7de3432af0d7e4c36d7025a089daa292f390d23a88268a77b24c8a3697cd3af

Tested source Git blob identities:
- collect22.py 5f345eb911e32321fc333874947ac1ca6d483e6b
- eval22.py 65beea8320812b8c9d3817f4dd5075243bdd2837
- identity22.py b95cee292ea00c4fe6ef57884a4a01a01540fa56
- probe22.py 0fd1d1dc970c4cd832da96d64d922f3204d49269
- test_probe22.py 8d9494ce5f18bb6e7081468473f7a4c80bf9fbc9
- train22.py d15eb071ce33d5c2b629d8f07ce149e76d075671
