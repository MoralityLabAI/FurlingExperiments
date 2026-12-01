# FURL-STATE-17: CPU evidence

Python 3.13.5, sklearn 1.8.0. Eight new tests and thirteen STATE-16 regression
tests pass. Six training histories (widths 16/32/48, seeds 172000/172001,
72 requested events) produce 39 decision states and 234 action labels.
Four states have no successful available action. One depth-four tree (15
nodes) is frozen before evaluation; no repeated fitting or seed statistics.

## Interrupted diagnostic replay

The unbounded 128-event replay of nine prior STATE-15 stress roots exceeded
the execution limit after two complete width-24 roots (170000,170001).
Only those two rows are retained; this is not a completed nine-root replay.

| Policy | Successful updates /256 | DD ticks | Rejected ticks | Exact audits |
| --- | ---: | ---: | ---: | ---: |
| Fixed medium | 156 | 482031 | 28695 | 156 |
| Fixed high | 172 | 749123 | 59380 | 172 |
| Escalate | 171 | 1408609 | 1032998 | 171 |
| High first | 159 | 606602 | 226761 | 159 |
| Learned | 171 | 629661 | 210855 | 171 |

No certificate violations in these 829 audits. The missing seven roots and
in-flight work from the interrupted run are not included in the comparison.

## Bounded fresh-root evaluation

Fresh roots 173000..173001 at widths 24/48/64, length 64, four policies,
six-second subprocess watchdog per run. All 24 workers return before their
deadline (8 complete episodes, 16 resource stops). The tree remains frozen.

| Policy | Completed /6 | Updates /384 | DD ticks | Rejected ticks | Exact audits | Missing audits | Decision seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed medium | 2 | 229 | 140800 | 63116 | 223 | 6 | 1.844 |
| Fixed high | 2 | 243 | 695958 | 293711 | 230 | 13 | 4.320 |
| Escalate | 2 | 242 | 1311056 | 1140350 | 229 | 13 | 11.473 |
| Learned | 2 | 242 | 784674 | 559190 | 229 | 13 | 7.274 |

All 911 independently audited updates have zero TV; 45 missing explicit
checks remain internally certified. Maximum learned certificate .00848994744,
below .01. No fresh run exceeds event or episode DD ledger limits. Learned
saves 40.15% counted ticks compared with escalation at identical update
coverage, but fixed high is stronger on this sample, one more successful
update and 11.31% fewer ticks than learned. No measured compute advantage over
fixed high. Both easy seed-173000 histories at 48 and 64 finish across all
four arms; all other histories stop early. Decision times exclude reference
audits and checkpoint IO; watchdog time includes both. Counts of work on
rejected proposals are charged in full for these completed workers.

The principal failure mode is the inability to meet the retained-node/error
gate; repeated escalation also spends work on rejected proposals. Larger
representations, improved cost models and rejection prediction require fresh
research. The cost proxy and tiny training set limit interpretation. DD ticks
exclude mixture processing, feature costs and arbitrary-precision cost. The
fresh workload was shortened after the diagnostic timeout. No real-model
results or full repository tests.

Executed source Git blob identities:
- resource17.py 30cd344f4f3107cb74fab2a4175dbc994b3ecda7
- benchmark17.py 02568ae551ee0e3e00a9f83c92978158c55e3cf2
- bounded17.py 3df4b5deec7c58a5f593ec309e4ee89abb1bfcb6
- test_resource17.py 5944ac24fcdc0d5a429e0fb752f0e344d8075450
