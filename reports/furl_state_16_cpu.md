# FURL-STATE-16 CPU evidence

Python 3.13.5, standard library runtime. Final focused suite: 13/13 tests, 384 exact trajectory/query checks, 477 approximate trajectory checks (one rounding update, one transactional stop), and 160 exact conversion roundtrips. Includes edge-rounding coupling, shared coins, adjacent swaps, large-product conversion, and capacity refusal. No certificate violations.

## Paired correlation diagnostic

Natural order, offline interleaved order, and online clustering share a 1024 retained-node cap. Fixed-order structured arms use exact updates only; online permits certified rounding but uses none.

| Width | Pair events | Natural completed / nodes | Grouped nodes | Online nodes | Implicit supports |
| --- | ---: | --- | ---: | ---: | ---: |
| 12 | 5 | 5 / 126 | 17 | 17 | 32 |
| 24 | 11 | 6 / 579 | 35 | 35 | 2048 |
| 32 | 15 | 6 / 839 | 47 | 47 | 32768 |
| 64 | 31 | 5 / 984 | 95 | 95 | 2147483648 |

All grouped and online paths complete exactly. Online 64-bit path uses 496 adjacent swaps, takes .1511 s for updates, and never rounds. Grouped fixed order takes .0589 s for updates and .0303 s for exact query at width 64. These are single-machine descriptive times. Explicit structured audits performed at widths 12/24 only (43 completed audits); larger support counts follow the analytic construction.

## Frozen STATE-15 stress replay

Nine 128-event histories at widths 24/48/64, roots 170000..170002. DD cap 1024, per-manager allocation/work limits 16000/50000; epsilon=1%. The combined fallback preserves the same mixture caps as STATE-15. Compare the prior archived learned policy receipt for the identical generator and roots. Its wall times are from a previous run and are not matched.

| Arm | Complete /9 | Updates | Exact audits | Missing audits | Max observed TV | Update s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| STATE-15 learned (prior receipt) | 2 | 478 | 460 | 18 | 0 | prior run |
| Natural DD | 1 | 234 | 234 | 0 | .003981743 | 1.564 |
| Online clustered DD | 2 | 532 | 528 | 4 | .001149624 | 7.203 |
| Mixture/DD fallback | 3 | 652 | 634 | 18 | .003039495 | 6.195 |

Combined routes recover three width-24 histories beyond the original stops, including one full history. Six combined paths remain incomplete. Max combined certified bound .007101135. Node count and mixture cells are different resource units; the additional fallback routes spend extra resources.

## Fresh-root test

Freeze the fallback; two roots 171000..171001 per width 24/48/64, 128 events. Same stress generator, no new workload family. Compare adaptive-first mixture with the same retry order, without diagrams.

| Arm | Complete /6 | Updates | Exact audits | Missing audits | Max observed TV | Update s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Mixture with retries | 0 | 173 | 158 | 15 | .005305117 | .666 |
| Mixture/DD fallback | 2 | 368 | 353 | 15 | .007249246 | 4.912 |

Combined max certified bound .009202135. The recovered 64-role root 171000 switches mixture->DD twice and DD->mixture twice. Four histories still fail. Across all three new benchmark sweeps there are 1950 exact independent audits with zero violations. The stress and fresh combined paths have 33 missing explicit audits; these remain internally certified, not independently enumerated. No statistical significance or real compute-efficiency claim. The cap units differ and arbitrary-precision arithmetic/workspace memory are not fully bounded.

Executed core/test source identities:
- weighted_dd.py 3ac1c9a269b35b68d8672050e70e55724357709d
- test_weighted_dd.py 5f3834d17ad631a721e14c24b5950ef9dc774479
- ordering16.py 3e229f9ba3326089c20c479b32c762a7162d459c
- hybrid16.py 710bc9716d254d3ded7b71db52eb6b9c9af36ce2
- test_hybrid16.py f8b460512eb18c04326050b84658fb353ca42bf1

After collecting the benchmark receipts, preserve custom mixture caps across conversion and tighten reorder argument validation; defaults used in the benchmark are unchanged. Final focused tests pass. Per-root receipts and all reproduction sources are in the local evidence archive. No learned capacity selector, live LLM, BPD/VPD, Verifiers runtime, or full repository tests.
