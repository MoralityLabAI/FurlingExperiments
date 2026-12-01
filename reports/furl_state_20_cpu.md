# FURL-STATE-20 CPU evidence

Frozen STATE-19 progressive scorer file models19.json SHA-256
23a70a6d8e83c92f56222cac5871bc5032cbeb72cd37c091521d7379a7b3b359.
Fitted gates20.json SHA-256
758fc7f7ee2d39a5e95cb4f7b52b7c5af5d0ea5958dcd5e0d263469675a6ba02.
Python 3.13.5, sklearn 1.8.0, CPU only. Nine new tests plus 36 inherited
STATE-16--19 tests pass, including incremental equivalence to STATE-19,
actual pass charging on recall, residual ledger, eligibility, and caps.

## Data coverage

Initial 18 collections at length 40 complete; added 16 collections at length
64 due to insufficient hard-state coverage. Longer sweep interrupted;
remaining test roots retried with 10 s subprocess watchdog. Two test
receipts incomplete (32 paired seed 180009 and 48 stress seed 180007); their
partial labels excluded. No outcome-based deletion of completed roots.

| Split | Completed collections / scheduled | Hard states | Eligible action labels | Zero-hard-state collections |
| --- | ---: | ---: | ---: | ---: |
| Train | 14/14 | 53 | 309 | 6 |
| Validation | 8/8 | 47 | 277 | 3 |
| Test | 10/12 | 22 | 128 | 6 |

201 derived train horizon rows, not 201 independent decision states. Test has
21 stress rows and only one paired row, insufficient cross-family evidence.
Eight test rows change top eligible action across depths; only one benefits
from deeper scoring, two exhibit degradation. On validation, 19 change top
choice, two benefit and eight degrade. Backward fitted gates are frozen before
runtime evaluation. Random depth probabilities estimated on validation recall
choices are (31,5,4,7)/47 for depths 1..4. Test realized passes are unmatched.

## Offline test (22 rows, longest available horizon)

| Arm | Mean passes | Mean first-choice regret | Net utility |
| --- | ---: | ---: | ---: |
| Fixed 1 | 1 | .00121193 | .72721 |
| Fixed 2 | 2 | .00095312 | .72447 |
| Fixed 4 | 4 | .01215394 | .70727 |
| Early | 1.18182 | .00121193 | .72667 |
| Recall | 1.22727 | .00121193 | .72653 |
| Random depth expectation | 1.72340 | .00284 | .72341 |
| Hindsight | 1.04545 | .00095312 | .72733 |

Validation net utilities: fixed1 .86729, early .84383, recall .84371,
fixed4 .82676. No learned advantage over depth one. Hindsight is noncausal.
The full precision metrics are in offline20.json. No recalls on validation/test.

## Frozen runtime test

Six fresh 48-event histories, widths 24/48/64, seeds 181000..181005, three
stress and three paired roots, eight policies. All 48 watchdog workers
complete. Two histories never require DD proposals in any arm. All 2304
updates pass internal 1% TV certificate; 2016 independent rational
enumeration checks and 288 unavailable (cap 4096). Max observed TV
.0005856799967617041; max bound .007083261208696303; zero violations.

| Policy | Updates | DD ticks | Rejected ticks | Mixture attempts | Passes | Decision s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed1 | 288 | 316147 | 54363 | 250 | 55 | 2.591 |
| Fixed2 | 288 | 315680 | 86290 | 250 | 110 | 2.843 |
| Fixed4 | 288 | 323354 | 101827 | 262 | 204 | 3.329 |
| Early | 288 | 348926 | 86290 | 250 | 87 | 3.010 |
| Recall | 288 | 348926 | 86290 | 250 | 87 | 3.131 |
| Random depth | 288 | 314236 | 54363 | 249 | 94 | 2.620 |
| Fixed high | 288 | 548869 | 0 | 232 | 0 | 3.222 |
| STATE-18 joint | 288 | 221200 | 0 | 290 | 0 | 2.727 |

Early/recall use 57.35% fewer passes than fixed4, but 10.37% more DD ticks
than fixed1. Zero recall decisions in both offline and runtime evaluation.
STATE-18 joint uses the fewest counted DD ticks, with more mixture attempts
than fixed1. Concurrent worker times are descriptive, not a controlled
CPU comparison. No significance claim. The teacher approximates policy-relative
first-choice utility; actual retry costs differ. Small hard-state samples,
incomplete test collectors, and all runtime episodes completing limit the
ability to assess the hardest capacity failures. No live transformer, actual
BPD/VPD, or full repository testing. The new gate does not establish a benefit
from adaptive depth relative to shallow inference.

Tested Git blob IDs:
- meta20.py b45a2f97dd69a71caaced1d18a6447a04a658aef
- collect20.py 340bbee98005b4a6e6d4984c68d23ff7a6414023
- train20.py 6ce36439480c63145f4870ceb72d28dafd7dff31
- eval20.py 1094a5366709e5224c0a875736d8e6f6bceb4764
- test_meta20.py 5e72b8cac38250423dfd75da56250abddd8eb591
