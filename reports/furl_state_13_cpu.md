# FURL-STATE-13: exact hybrid memory CPU evidence

Python 3.13.5, standard library only. Eight focused tests passed; 384 exact random trajectory/query comparisons and 576 approximation-bound checks, plus heap conversion, correlation, reset and transactional-failure checks. Benchmark: 15 structured histories and 16 mixed histories; 1,995 additional exact rational oracle audits. Fifteen of sixteen mixed histories complete (128 events); width 32 root 2 stops after 75 events due to sparse capacity. Maximum observed TV 0.009765625 and maximum recorded final bound 0.0099881965474, within 1%. The 32-bit uniform-to-replacement diagnostic rejects before mutation under the 128-atom cap. No benchmark error violation.

## Structured results

All 15 hybrid structured paths completed exactly. Nine structured paths also completed within the explicit reference cap and agreed exactly in state and role report. Six reference paths stop at 4096 supports, with no full-path timing claimed. The implicit support counts for capped paths follow from the independent group-removal construction.

| Width | Group size | Implicit supports | Stored cells | Hybrid update ms | Hybrid query ms |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 12 | 1 | 2048 | 23 | .35 | .79 |
| 16 | 2 | 256 | 17 | .29 | .63 |
| 32 | 1 | 2147483648 | 63 | 6.21 | 10.70 |
| 32 | 2 | 65536 | 33 | .78 | 3.25 |
| 32 | 4 | 256 | 17 | .40 | .69 |
| 64 | 1 | 9223372036854775808 | 127 | 6.21 | 77.38 |
| 64 | 2 | 4294967296 | 65 | 2.59 | 19.74 |
| 64 | 4 | 65536 | 33 | 1.21 | 3.65 |

For 12-bit singleton removal the explicit reference update/query times were 8.67/9.90 ms. For 32-bit group size 4 they were .94/3.39 ms. In small groups the sparse reference can be faster (8 bits, group size 4: .01/.01 ms vs .12/.07 ms). No robust speedup or optimal routing claim. The 64-bit singleton path's peak traced Python allocation was 577076 bytes, including the query; no process RSS measurement. The exact query report sums to one for every structured path.

## Limits

The controller chooses block-first with conservative conversion and bounded refactorization, not a learned or cost-optimal routing policy. The benchmark is synthetic; cell counts and timings are specific to these workloads and exact rational arithmetic. A mixture representation could handle the large uniform-to-replacement case without enumerating it. Unsupported updates may fail even when a better approximation or representation exists. The benchmark uses a fixed small set of roots; no significance claim. No live transformer, BPD/VPD, Verifiers runtime, or repository-wide regression tests.
