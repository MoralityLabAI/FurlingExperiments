# FURL-STATE-23 CPU evidence

Python 3.13.5. Ten new tests and 63 inherited tests pass (73/73). New tests include 256 exact local-TV comparisons on diagram and mixture laws, 48 repeated-kernel composition checks, 1080 random certified trajectory updates, 30 exact cached-repeat checks, fused materialization, canonical reset/replace matching, inherited-bound contraction and transactional refusal. All checks pass.

## Frozen ordinary roots

Six fresh 48-event roots (194000..194005), widths 24/48/64, stress and paired families, episode DD budgets 80k/150k/1.5M. Six policies. Each completes 3/6 histories and 231 updates with 195047 DD ticks. The five probing policies each charge 49416 read visits and process 19 identities (including zero-rate events). Greedy/lazy each skip two additional nonidentity updates; reserve variants each skip one. No cached runs or fused execution on ordinary roots. Fixed high takes 1.7663 aggregate decision seconds, lazy 1.9933 s; these times exclude audits and are descriptive, with three concurrent workers. No coverage or DD-work advantage. Per arm: 183 exact audits, 48 missing due to explicit support cap. Greedy/lazy maximum audited TV .00823974609375. No bound violation.

## Targeted suffix experiment

Nine preconstructed exact DD laws, 4096 supports each, widths 24/48/64, seeds 195000..195008. Suffix length 24. The repeat condition repeatedly removes a role present with probability 1/128, acceptance 1/2, episode DD budget 512. The flush condition uses initial probability 1/64 and the same acceptance, budget 1800. The alternating condition alternates between two rare roles (each initial probability 1/128), budget 1800. Remaining ten variable roles diversify support count and law; a permanent anchor ensures nonempty intersections. Initial construction and audit are excluded from decision timings, equally across arms. These cases deliberately favor testing the algebraic mechanism; they are not representative of ordinary workloads.

| Policy | Full /9 | Updates /216 | DD ticks | Read visits | Exact audits | Max observed TV |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| fixed_high | 0 | 60 | 12336 | 0 | 60 | 0 |
| identity | 0 | 60 | 12336 | 2720 | 60 | 0 |
| greedy | 0 | 97 | 12336 | 4192 | 97 | .0078125 |
| reserve | 0 | 87 | 12336 | 3760 | 87 | .00390625 |
| lazy | 6 | 183 | 6079 | 2064 | 183 | .0078125 |
| lazy_reserve | 6 | 179 | 7477 | 2176 | 179 | .00390625 |

All targeted updates are independently audited. Repeat: fixed high 6/72 updates; greedy 15; lazy 72 with zero DD ticks, 136 diagnostic reads and 69 cache hits. Flush: fixed high 27/72; greedy 43; lazy 72 with 679 DD ticks, 272 reads and three fused materializations. Alternating: fixed high 27/72; greedy and lazy each 39, exhausting 5400 DD ticks in aggregate. No lazy cache hit on alternating cases. Thus six completed histories arise specifically from identical contiguous transition structure. Half-reserve lazy completes the same six with more construction, less observed error. All policies share the fixed-high fallback and per-root budgets; diagnostic reads are a separate resource, not free total compute.

## Combined audit

90 policy/root runs return within watchdog, 30 complete and 60 explicit stops. 2052 successful updates, 1764 independent exact enumeration comparisons, 288 missing enumerations. Max observed TV .00823974609375; max certificate .009999752044677734. Zero certificate violations. All stop outcomes retained in raw receipts. No trained models or live LLM runs in STATE-23. No repository-wide CI, total CPU/FLOP equality, process RSS enforcement, or optimal computation policy established. The controller depends on ownership of unchanged cached representations; the mathematical theorem assumes idempotent maps and the declared game kernel.

Tested source Git blob identities:
- skip23.py 3331e851a5e86c9b67bfc75cc5c9b79b5e1eb62c
- test_skip23.py 277a0716b1edd55ec801f3546cf2eefbba2480ab
- benchmark23.py 6e3739f4dab9c3602e9c4bb1c1c945c2bf775c00
