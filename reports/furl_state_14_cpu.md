# FURL-STATE-14 CPU receipts

Python 3.13.5, standard library. Final focused suite: nine tests passed, 750 exact trajectory/query checks (three routes), 600 approximation checks, zero certificate violations. Initial eight-test suite had 500 exact checks. Tests include no guaranteed individual bit, shared acceptance coin, exact conversion, deliberate rejection, reset and 64-bit replacement. The STATE-13 hybrid.py dependency matches blob a9f5444783ca75e41cee2d064abba65b68aa37e0.

## Structured large-law replacement

Start with n-1 independent fair singleton removals with permanent anchor; uncertain replacement with support 1, uncertain intersection excluding that bit, then uncertain reset. STATE-14 block-first mixture completes all four paths exactly. STATE-13 stops at the replacement. Initial support count is 2^(n-1), before replacement. Only width 12 is fully enumerated in this benchmark; the analytic 64-bit replacement report is separately tested.

| Width | STATE-14 turns | STATE-13 turns | Final cells | Final components | Mixture update ms | Query ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 12 | 14 | 11 | 47 | 3 | 1.77 | 1.16 |
| 16 | 18 | 15 | 63 | 3 | 2.24 | 2.07 |
| 32 | 34 | 31 | 127 | 3 | 6.81 | 11.15 |
| 64 | 66 | 63 | 255 | 3 | 24.88 | 84.39 |

64-bit traced Python allocation peak 641452 bytes, including query. No full-path speedup claimed over truncated STATE-13. Exact zero error certificates.

## Diagnostic mixed streams

16 histories, widths 8/12/16/32, four roots, 128 events, 1% budget. STATE-13 cap 128 sparse atoms, local merge 64; STATE-14 cap 32 mixture components, 2048 stored cells, local merge 64. All completed steps audited (7,369 total across arms).

| Arm | Completed | Steps | Max observed TV | Total update s | Peak cells |
| --- | ---: | ---: | ---: | ---: | ---: |
| STATE-13 | 14/16 | 1933 | .00988770 | .164 | 112 |
| Block-first mixture | 12/16 | 1864 | .00651381 | 1.271 | 1107 |
| Branch-only mixture | 7/16 | 1524 | .00924683 | 1.576 | 1024 |
| Adaptive recoding | 16/16 | 2048 | 0 | .675 | 354 |

Adaptive recoding performed 851 exact conversions. It was added after observing initial mixture failures, so this comparison is exploratory. All failed histories retain their prior certificate; a separate cap-four zero-budget replacement diagnostic stops at step four, with omitted mass .0625 and prior state unchanged.

## Fresh-root replication

Freeze the recoding rule; widths 24/48/64, four new roots, 256 events, same generator family. All exact references complete; 6,441 audited steps across three arms. No missing audits.

| Arm | Completed | Audited steps | Max observed TV | Total update s | Peak cells |
| --- | ---: | ---: | ---: | ---: | ---: |
| STATE-13 | 2/12 | 1753 | .00988770 | .427 | 123 |
| Block-first mixture | 0/12 | 1616 | .00765710 | 4.977 | 2047 |
| Adaptive recoding | 12/12 | 3072 | .000146786 | 3.405 | 2041 |

No certificate violations. Cap units are different and these are not resource-matched comparisons. Timing is descriptive single-process CPU wall time and includes early stops for incomplete arms. Peak cells exclude temporary proposals and rational size; traced allocations exclude RSS. The first-hit rule and mixture bound are exact, but no optimal routing or general factor-graph inference is claimed. No live model, learned routing, BPD/VPD, Verifiers runtime or full repository suite was run.
