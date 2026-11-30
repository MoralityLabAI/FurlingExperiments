# FURL-STATE-15: certificate-constrained representation selection

## Decision problem

A runtime state consists of a mixture representation, inherited TV bound B,
resource caps, and current event e. An action chooses one of three STATE-14
routes: hybrid (block-first), adaptive (exact recoding), or branch (first-hit
branching). Each attempts the same public-state kernel. A proposal is admissible
only if its retained representation meets the component/cell caps and the exact
rational certificate satisfies B' <= epsilon. The controller uses a shallow
copy with independent route counters; STATE-14 step constructs fresh proposals
and commits only after its checks. Rejected proposals do not alter the source
state. This gives a shielded policy: by induction, every successfully committed
state satisfies the same bound regardless of the router's prediction accuracy.
If all proposed routes fail, the step is rejected. This safety property concerns
predictive TV error in the declared finite game; it does not ensure completion,
process memory limits, or optimal representation choice.

All policies have epsilon=1/100, cap 24 components, 32*n retained cells and
local merge cap 64. A fixed policy tries one route. Retry-matched fixed policies
try a preferred route and then the remaining routes in canonical order. The
learned and planning policies rank the three routes and commit the first
admissible proposal. A failed proposal adds real time but no successful-action
cost. The declared successful-action proxy is

    1 + retained_cells / n + post_recoding_proposals / 4 + 1[action=adaptive].

An incomplete trajectory adds 1000 per uncompleted event. This hand-designed
proxy prices storage, candidate count and adaptive-route overhead, but is not a
FLOP or time model. In particular the candidate count is measured after exact
recoding and excludes some temporary work. Wall time and storage are reported
separately. The finite penalty is not a universal lexicographic objective.

## Hindsight distillation

At each training state, enumerate feasible first actions and then feasible
second actions on the actual next event. Label each first action with its
minimum two-event cumulative proxy (failure cost 1000 per uncompleted event).
The two-event teacher has privileged future access and is neither an online
policy nor an optimum over the complete trajectory. Rotate the roll-in action
order and label every other visited state. Train three multi-output decision
tree regressors (depth six, leaf size >=8) on the same training data, changing
only tree random_state. Runtime features depend only on the current state and
event: width, relative occupancy, log atom upper bound, error budget usage,
maximum component mass, anchored mass, affected-block count, largest block,
mask density, acceptance rate and operation. JSON exports retain tree
thresholds, child links and leaf costs; inference does not require sklearn.
The one-step greedy and two-step hindsight controls enumerate proposals and
then re-execute the chosen action; measured time includes this overhead. Receipt
attempt counts cover only execution retries, not planning proposals. Audit
snapshots are retained separately; no process-level memory benchmark.

## Experimental splits and reproducibility

Train on widths 8/16/24, five roots per width and two workload families
(mixed and periodic-reset burst), length 48. Test on disjoint seeds at widths
12/32/48, three roots per width/family, length 96. After this benchmark, add
retry-matched fixed controls on the same histories and a fresh longer-burst
stress set at widths 24/48/64, three new roots, length 128, without forced
periodic resets. The stress workload was selected after the initial benchmark;
the tree is frozen, but this is exploratory out-of-family stress, not a
preregistered confirmation. Independent exact rational oracle audits cap
reference and explicit component expansion at 8192 atoms; missing audits
are counted and not treated as zero error. All successful updates still pass
the runtime certificate. Training seeds share the same data and may produce
identical policies; no independent-seed significance claim.

Run beside STATE-13 hybrid.py and STATE-14 mixture.py (Python 3.10+, sklearn
for fitting):

    python -m unittest -v test_routing test_mixture
    python benchmark15.py
    python followup15.py

Outputs: trees.json, receipt.json, followup_receipt.json. No live LLM, actual
BPD/VPD, or Verifiers runtime integration. The next research task is to enlarge
the action set with correlated mixture recoding or bounded decision diagrams;
a learned ranking cannot rescue a state if no available route is admissible.
