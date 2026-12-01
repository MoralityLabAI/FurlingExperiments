# FURL-STATE-25: selective materialization policy evaluation

**Status:** CPU-only exploratory experiment. The existing STATE-24 greedy policy remains the default.

STATE-25 exposes one-step choices to defer or materialize one pending kernel. Deferral requires the existing exact certificate; early materialization is offered with multiple pending kernels once the current error bound reaches half the budget. Every materialization is checked using the inherited exact certificate and remaining resources. A failed proposal preserves the ordinary fallback and charges attempted work. The teacher explores candidates transactionally with a private ledger, then follows greedy for up to three further events. It has privileged future-event access and its exploratory work is separately accounted for. It does not solve an optimal four-step search or model full fallback value after a failed first proposal.

## Experiment

Fixtures have 20 intersection updates, rare/ordinary bits and four masks chosen in disjoint, overlapping or mixed patterns; DD budgets are 350/700/1400/2800 ticks. Training: seeds 197000..197011 at widths 12/16 (24 histories); held-out: 198000..198007 at widths 12/24 (16 histories); runtime: 199000..199005 at widths 16/32 (12 histories). Splits are disjoint by root seed. Each decision has 16 current-state/action features. The direct tree predicts a policy-relative return `completed - ticks/5000 - reads/50000` with depth 5, minimum leaf 8, random state 25. A relative-advantage tree (depth 4, minimum leaf 12) uses the action, greedy action and their difference, with a threshold chosen using three training-root-group folds. All threshold candidates tied at zero realized advantage; tie-breaking chose 10.0, equivalent to abstention in this experiment. The guarded model was developed after inspecting the initial direct-tree diagnostic; the runtime roots are separate. Python 3.13.5; scikit-learn 1.8.0. No GPU.

| Split | Decisions | Candidate labels | Greedy mean regret | Direct-tree mean regret |
| --- | ---: | ---: | ---: | ---: |
| Train | 355 | 1396 | .00121977465 | .02344371831 |
| Held-out | 209 | 813 | .03111196172 | .07054956938 |

Held-out greedy is suboptimal in 58/209 decisions under the policy-relative teacher. Direct tree changes 73 choices, with 25 better and 44 worse realized returns (four ties). Guarded selection equals greedy. Candidate scores use the current horizon-truncated teacher return; horizon length is not explicitly encoded at deployment. Training samples are correlated within roots. This is a negative learning result, not evidence of general impossibility.

## Runtime (12 fresh histories per arm; 240 requested updates)

| Policy | Full | Updates | DD ticks | Reads | Exact audits |
| --- | ---: | ---: | ---: | ---: | ---: |
| STATE-24 | 9 | 192 | 8693 | 23737 | 192 |
| STATE-25 greedy | 9 | 192 | 8693 | 23737 | 192 |
| Smallest-mask heuristic | 6 | 165 | 10154 | 21994 | 165 |
| Learned direct | 9 | 192 | 10768 | 21503 | 192 |
| Guarded | 9 | 192 | 8693 | 23737 | 192 |
| Privileged lookahead | 10 | 213 | 9007 | 39159 | 213 |

All 72 runs returned. All 1146 committed runtime updates were audited with exact enumeration. Maximum observed TV .009954284472107416; maximum published bound .009998321533203125; zero violations. The lookahead row excludes its separate 88313 exploratory DD ticks and 500956 reads. Training/test roll-ins additionally had 412/242 independently audited updates. The learned direct policy uses 23.87% more DD ticks than greedy at equal coverage. Reads, DD ticks, mixtures and actual time are not equivalent resources. Exact tests for STATE-24 parity, arbitrary-score shielding, transactional counterfactuals, zero budget, guarded default, read-limit refusal and prediction pass. 7 new + 80 inherited = 87 tests passed. This is a targeted constructed workload with only six runtime root seeds (each at two widths), no population significance or actual FLOP/RSS matching. No live LLM or repository-wide CI.

## Reproduction

Run alongside STATE-13 through STATE-24 dependencies (complete local archive includes them):

    python gym25.py train
    python gym25.py test
    python gym25.py fit
    python guard25.py
    python gym25.py eval
    python -m unittest -q test_select25 test_group24 test_skip23 test_probe22 test_refine21 test_meta20 test_recursive19 test_voc18 test_resource17 test_weighted_dd test_hybrid16

`tree25.json` and `guard25.json` are frozen models; `collect25_*.json`, `fit25.json`, `guard_cv25.json`, and `eval25.json` are receipts. Future experiment: expose remaining event horizon and generate paired futures with identical observable features but materially different optimal actions; separately evaluate history-conditioned prediction and cheap cost lower bounds. Retain the certificate gate and greedy default.
