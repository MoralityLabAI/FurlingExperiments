# FURL-STATE-18: conditional value of computation

## Joint action outcomes

At a decision state s, model a joint vector indexed by the available computational actions. Each outcome records success, counted DD work, mixture attempts, failure category, and successful events in a two-event fixed-high continuation. Unlike independent action marginals, this empirical law preserves correlations between failures at different allocation tiers. All labels come from independent proposals on the same training state. The successor continuation is privileged offline supervision, not a runtime input. Successful proposals still require the STATE-17 certificate and resource gates.

For two actions A and B with fixed costs c_A,c_B and common success reward, no budget clipping, and stopping at the first success, the success probability is P(A union B) in either order. Expected cost of A then B is c_A+(1-P(A))c_B; reversing the order gives c_B+(1-P(B))c_A. The first order is preferred when P(A)/c_A >= P(B)/c_B for positive costs. Independence is unnecessary for this adjacent-pair identity; all probabilities are conditional on previous failures. If successful actions have different constant continuation rewards R_A,R_B, the difference in expected utility (A first minus B first) is P(A intersect B)(R_A-R_B)+lambda(P(A)c_B-P(B)c_A). Conditional outcome dependence, variable costs, budget clipping and successor value complicate the ordering beyond this simple identity. In particular, deterministic success of an action on a hidden state cannot be resampled as an independent Bernoulli trial.

## Runtime planner

Fit an empirical nearest-neighbor outcome model on STATE-17 features. Select at most 16 closest training states, with distance sum_i ((x_i-z_i)/max(1,abs(x_i),abs(z_i)))^2. Normalize weights exp(-2 distance). Upon an observed failure, multiply the corresponding scenario weight by .06 if that action was a success in the scenario, .35 if the failure category differs, and 1/(1+abs(observed_ticks-scenario_ticks)/12000) for work proximity. These factors are heuristic, not a calibrated Bayesian likelihood. Keep the complete outcome vector in each weighted scenario. Failure categories are heuristic interpretations of runtime reasons, which can summarize several rejected internal routes.

Evaluate all distinct ordered prefixes of length at most three over the remaining actions, including the empty stop plan. On each scenario, deduct counted work and mixture attempts from that scenario's balance. If an observed full-budget action would exceed the hypothetical remaining balance, conservatively predict failure with clipped cost. Stop at the first predicted success, with reward 1+.2 min(f,max(0,H-1)), where f is the stored number of successful events in the following two-event fixed-high continuation, and H is remaining episode length. The immediate-reward control omits the continuation bonus but still searches action prefixes. Every attempted action costs lambda times (DD ticks + 250 mixture attempts), where lambda=.25/max(20000,min(120000,remaining episode DD balance/(1+.1H))). This is an explicit scarcity-dependent price, not a learned global value function or a CPU-time objective. The work price is recomputed at the next real decision. Execute only the first selected action and replan after a failed attempt. The unconditioned control ignores observed failure evidence but still removes attempted actions and debits their actual work. All policies share the mixture-first prefix when currently in mixture mode. A predicted stop ends the episode; no proposal is treated as certified solely by the learned model.

The optimization is exact over the declared finite prefix candidates and empirical scenarios; it is not a globally optimal POMDP solver. Clipped-action predictions and softened failure weights are approximations. Continuation labels use the original training balance after the individual action, not the simulated cost of preceding failures, and a fixed-high followup rather than the deployed policy. No held-out future events are used during execution. The learned continuation target in this pilot has little variance, which limits conclusions about long-horizon value estimation.

## Evaluation and reproduction

Training uses six 56-event stress histories at widths 16,32,48, seeds 174000 and 174001. Sample hard mixture states, every fourth diagram state, and terminal failures with two subsequent events available in the generator. Evaluate action prediction by holding out an entire root seed across widths. The held-out seeds for policy evaluation are 175000 and 175001, widths 24,48,64, length 64. Use six policies, no parameter tuning on these roots. The separate retrospective stop audit reconstructs the exact prior state and independently tries every unattempted action using the original remaining balance. These audit attempts cost real offline work; absence of a feasible retry is not an impossibility proof for all other earlier choices or representations. Oracle enumeration is limited to 4096 supports; unavailable checks are counted separately. Subprocess watchdog is eight seconds per policy/root, including auditing and checkpoint writes.

Run beside STATE-13 through STATE-17 scripts. A frozen model is shipped as model18.json.gz; decompress once, or regenerate using train mode:

    python -c "import gzip,pathlib; pathlib.Path('model18.json').write_bytes(gzip.decompress(pathlib.Path('model18.json.gz').read_bytes()))"
    python -m unittest -q test_voc18 test_resource17 test_weighted_dd test_hybrid16
    python benchmark18.py train
    python diagnostics18.py
    python benchmark18.py eval
    python stop_audit18.py

Skip train to use the shipped frozen model. Python standard library only for the new controller; the previously frozen STATE-17 tree is required for its control. Model SHA-256 (uncompressed): 1b1ba33938809dbb0f64f367200c35730b98ae670996296e4ba5cb6334f309cc.

No live model, actual BPD/VPD, process RSS cap, learned global continuation value, or repository-wide regression suite. All values are synthetic public-state predictions. DD ticks do not meter all planner, conversion, mixture, or arithmetic costs.
