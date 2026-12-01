# FURL-STATE-24 CPU receipt

Python 3.13.5. Seven new tests plus 73 inherited tests pass (80/80).
128 exact mass-query comparisons, 16 joint-coupling and reversed-order
comparisons, 960 random trajectory checks, a 24-event alternating
trajectory, inherited-error/reset checks and explicit noncommutation
and zero-budget refusal tests. All pass.

Four policies, 24 roots, 96 benchmark runs. All return a receipt: 37
complete histories and 59 resource stops. Reuse six ordinary roots and
nine constructed STATE-23 roots (15 total). Nine new roots 196000..196008
at widths 24/48/64 and length 36; triple, overlapping and incompatible
masks; 2400 DD ticks per root. The 1% TV budget and underlying fixed-high
fallback are common; diagnostic reads are separately capped. Initial
support construction is excluded from targeted suffix costs. These are
designed cases for the mechanism, not representative workload samples.

| Workload | Policy | Complete | Updates | DD ticks | Reads |
| --- | --- | ---: | ---: | ---: | ---: |
| Ordinary (6) | fixed_high | 3 | 231 | 195047 | 0 |
| Ordinary | lazy | 3 | 231 | 195047 | 49416 |
| Ordinary | union | 3 | 231 | 195047 | 49450 |
| Ordinary | selective | 3 | 231 | 195047 | 49505 |
| Old structured (9) | fixed_high | 0 | 60 | 12336 | 0 |
| Old structured | lazy | 6 | 183 | 6079 | 2064 |
| Old structured | union | 4 | 156 | 10778 | 2880 |
| Old structured | selective | 9 | 216 | 1296 | 1224 |
| Alternating subset (3) | fixed_high | 0 | 27 | 5400 | 0 |
| Alternating subset | lazy | 0 | 39 | 5400 | 1656 |
| Alternating subset | union | 0 | 39 | 5400 | 1592 |
| Alternating subset | selective | 3 | 72 | 617 | 816 |
| New triple/overlap (6) | fixed_high | 0 | 48 | 14400 | 0 |
| New triple/overlap | lazy | 0 | 72 | 14400 | 2970 |
| New triple/overlap | union | 0 | 86 | 14400 | 3360 |
| New triple/overlap | selective | 6 | 216 | 4830 | 2732 |
| Incompatible (3) | fixed_high | 0 | 17 | 7200 | 0 |
| Incompatible | lazy | 0 | 42 | 7200 | 2688 |
| Incompatible | union | 0 | 42 | 7200 | 2688 |
| Incompatible | selective | 0 | 42 | 7200 | 2688 |

Alternating is a subset of old structured; do not double count it.
The nine alternating/triple/overlap histories reach 288/288 updates under
selective with 5447 DD ticks, vs 111/288 and 19800 ticks under lazy. Each
of those nine selective histories has exactly one selective materialization.
The ordinary roots show no coverage or DD-work advantage; incompatible
roots show no improvement over lazy. Group deferral without materialization
can do worse than STATE-23 because it lacks that controller's fused flush.

| Policy | Full /24 | Updates /828 | DD ticks | Reads | Exact audits | Unavailable |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| fixed_high | 3 | 356 | 228983 | 0 | 291 | 65 |
| lazy | 9 | 528 | 222726 | 57138 | 438 | 90 |
| union | 7 | 515 | 227425 | 58378 | 425 | 90 |
| selective | 18 | 705 | 208373 | 56149 | 615 | 90 |

2104 successful updates; 1769 exact enumeration checks and 335 unavailable.
Maximum observed TV .009746551517309854; max certificate
.009999990463256836. Zero observed certificate violations. The incompatible
workload exceeds the oracle cap immediately, so its updates have internal
certificates but no independent enumeration checks. Small-width conflicting
maps are independently tested. Selective makes 15 successful materializations
across all histories. The initial diagnostic implementation attempted a
redundant flush with no pending history; the final code removes that retry
and reuses its local query cache. Grouped arms were rerun on all 24 roots,
with controls rerun as needed. Final source hashes verified against local
tested files. Timings are descriptive and concurrent; DD counts exclude
read and mixture costs and do not demonstrate total speedup. No learned
models, live LLM, full repository suite, or resource-matched process RSS.

Source Git blob IDs:
- group24.py c71af68138bf210dccf55d9c6d86442297508c06
- test_group24.py 636f73c841b5e31f2329e6a6653679aab0947640
- benchmark24.py 7056d53709993169220f90725535c3af365ba15e
