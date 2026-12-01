# FURL-STATE-21 CPU receipt

Python 3.13.5, PyTorch 2.10.0+cpu. Eight new tests and 45 inherited
STATE-16--20 tests passed (53/53). Six correction fits, 1,158 trainable
parameters each, 400 optimizer steps, seeds 11/29/47. Frozen STATE-19 base
unchanged; exact portable correction parity tested against PyTorch.

## Data

| Group | Train | Validation | Test |
| --- | ---: | ---: | ---: |
| Initial controlled | 36 | 18 | 24 |
| Budget challenge | 24 | 12 | 16 |
| Legacy STATE-20 | 53 | 47 | 22 |

130 new states, 780 first-action proposals, 2,340 action/suffix trajectories,
693 independent successful first-action audits. All 78 initial-suite states
complete all continuations; preferred first action changes from horizon 1
to 4 in 31 cases, mostly small cost differences. The challenge suite is a
post-diagnostic design, with 169 successful-first trajectories that fail
before the four-event horizon. 113 total training states and 381 derived
horizon examples. Root groups are disjoint within each controlled suite.

## Offline first-choice regret

Three-seed mean for trained arms. Each correction arm also executes one
base pass. No independent population confidence claim.

| Arm | Corrections/depth | Initial test (24) | Challenge test (16) | Legacy test (22) |
| --- | ---: | ---: | ---: | ---: |
| Frozen | 1 | .000856 | .099610 | .001212 |
| Frozen | 4 | .000856 | .062487 | .012154 |
| Residual | 1 | .000615 | .019034 | .001681 |
| Residual | 2 | .000485 | .005002 | .001939 |
| Residual | 4 | .000372 | .005002 | .076130 |
| Direct | 1 | .000716 | .104585 | .017492 |
| Direct | 2 | .000645 | .050572 | .019215 |
| Direct | 4 | .000617 | .089292 | .071291 |

On challenge test, residual2 improves regret 94.98% vs frozen1 and
achieves .014002 net regret including .003 per pass, compared to .102610
for frozen1 and .059572 for direct2. Challenge validation frozen1 regret
.000007, residual2 .000010; this large split difference makes a uniform
promotion premature. Legacy test reuses known earlier evaluation cases;
frozen shallow is stronger. Repeated residuals can degrade; not a certified
contraction. Test challenge contains only 16 states in eight root groups.

## Fresh runtime

Six 48-event roots at widths 24/48/64, seed 188000..188005; stress/paired,
three budget levels (80k/150k/1.5M counted DD ticks). All 48 workers return
before watchdog; 16 complete episodes and 32 explicit stops. Each policy
finishes 2/6. Selected seed 11 a priori for runtime; not three-seed runtime.

| Policy | Updates | DD ticks | Failed ticks | Mixture attempts | Passes | Exact audits | Missing audits | Decision s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fixed_high | 219 | 363549 | 43326 | 214 | 0 | 181 | 38 | 2.900 |
| voc_joint | 228 | 302443 | 148226 | 249 | 0 | 190 | 38 | 4.009 |
| frozen_1 | 217 | 358314 | 232434 | 217 | 22 | 179 | 38 | 3.755 |
| frozen_4 | 232 | 487299 | 267185 | 242 | 88 | 193 | 39 | 5.708 |
| residual_1 | 231 | 515807 | 297707 | 214 | 72 | 193 | 38 | 4.597 |
| residual_2 | 231 | 518124 | 300024 | 214 | 108 | 193 | 38 | 4.639 |
| residual_4 | 231 | 543222 | 325122 | 214 | 180 | 193 | 38 | 5.118 |
| direct_2 | 232 | 515807 | 263852 | 214 | 111 | 193 | 39 | 4.543 |

1,821 successful updates, 1,515 independent exact oracle checks, 306
unavailable enumerations; zero certificate violations. Maximum observed
TV .0061725612647702734; max certificate .008269541453631879. Residual arms
recover 14 updates over frozen1, entirely from seed 188002; frozen4 recovers
15. Residual2 adds no runtime coverage over residual1, and consumes more
DD work and passes. STATE-18 uses least counted DD work with 228 updates,
so coverage differs. No total CPU speedup or universal policy improvement.
Some runs use no DD work. Three-worker concurrency means timing is descriptive.
Full repository regression, live transformer integration, BPD/VPD, and a
new adaptive exit model remain open.

## Tested Git blob identities

- collect21.py bcec79afa5bf256fdb5ec7a4514db8afd043c2ec
- refine21.py 3942c82fb083c7a25b6e1fc11f1ec9948ad6863e
- train21.py 72457be9ff1ea46b6824e00dae5c2471d875a48c
- eval21.py 127169b632a38ee6dfd8da22dfb4ed56a3c21156
- test_refine21.py 0aae8c717f53e73d26bc2c93bdd490c40d57dba7

Model SHA256:
- models19.json 23a70a6d8e83c92f56222cac5871bc5032cbeb72cd37c091521d7379a7b3b359
- models21.json afa09f2c6b47b01f2a16c1cf02597d8ba1b088a2cfadadc6d9e2628558f51171
