# FURL-STATE-01 synthetic controller smoke

The standalone controller and its focused tests were executed in an isolated
Python environment. 13 tests passed. Discovery contains 432 episodes and
216 matched user-script pairs. Each of four policies completed every episode.

| Baseline | Mean reward | Late score | Late shift score |
|---|---:|---:|---:|
| Oracle | 1.000000 | 1.000000 | 1.000000 |
| Sticky initial state | 0.734375 | 0.645833 | 0.541667 |
| Uniform | 0.703125 | 0.729167 | 0.541667 |
| Latest surface mention | 0.484375 | 0.145833 | 0.541667 |

The uniform policy has a higher final score than sticky; use the absolute and
paired diagnostics together. These are deterministic synthetic policies, not
live language model results. The oracle reads the constructed target sequence.
The confirmation flag protects the execution path only: templates are public.

Local Git blob identities of tested files:
- state_persistence.py: b8dd549362c314c6f99c5941e64fba67f43f6ac2
- test_state_persistence.py: 4af7c161cda29774d74885542e269cf32c914f38

The isolated environment lacked the Verifiers package and could not reach
GitHub; the framework adapter and the full repository suite were not run.
No confirmation model run, SAE capture, or causal intervention was performed.
