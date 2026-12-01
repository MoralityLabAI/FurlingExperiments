# FURL-STATE-17: budgeted representation allocation

## Resource ledger

Extend STATE-16's shielded representation controller with a shared per-event
work ledger and episode balance. Charge every admitted invocation of the
existing decision-diagram Manager.tick method, even when the proposal is
later rejected. Each action has a separate total tick allowance spanning
all managers instantiated during the attempt. A proposal cannot proceed with
another counted tick after exhausting either allowance. No work is refunded
on rejection. The ledger is process-local and single-threaded; the temporary
method wrapper is restored on exit, including exceptional exits. Each event
also has a cap of six mixture route attempts. Mixture attempts and DD ticks
are separate counters, not interchangeable resource units.

The low/medium/high tiers use retained nodes 512/1024/2048, manager allocation
limits 4096/16000/32000, per-manager tick limits 12000/50000/100000, total
proposal tick limits 12000/40000/80000 and adjacent-swap caps 0/32/64. The
shared event limit is 120000 DD ticks, the episode limit 1500000. The state
uses the same mixture capacities and TV budget as STATE-15/16. At zero DD
balance a mixture route may still succeed. A successful proposal must advance
exactly one event and satisfy its rational TV certificate; unsuccessful proposals
leave the prior state unchanged. By induction, this preserves the inherited
TV guarantee and the counted resource bounds for any policy ranking actions.
The certificate concerns fictional public-state prediction, not real identity.

These counters do not measure FLOPs, Python integer bit complexity, complete
CPU work or process RSS. Traversal, feature extraction, mixture processing,
DD-to-mixture enumeration and oracle auditing are not fully metered by ticks.
The mixture route-attempt cap does not bound the cost of each attempt. The
bounded benchmark adds a separate subprocess watchdog and checkpoints.

## Learned action allocation

Actions are low direct, medium direct, medium cluster, high direct, high
cluster and mixture. Mixture states always first try adaptive/hybrid/branch
mixture routes. If those fail, rank DD proposals; diagram states can also
rank a conversion to mixture. Exact compilation uses block-grouped order;
this controller does not expose STATE-16's additional natural-order compiler
retry. Each policy tries its allowed actions until one passes the gate or
all have failed. Fixed-medium and fixed-high each try one DD action plus
mixture fallback. Escalation and learned allocation rank the same full
six-action set. Per-action scores use offline single-event independent
proposals from the same state, with equal remaining budget. Success cost is
counted ticks + 4 retained cells/nodes + 250 mixture attempts; failure cost
is one million plus consumed ticks. This is a hand-designed proxy; it does
not measure actual storage equivalence or future costs. Fit a multi-output
regression tree (depth four, leaf size four, random state 17). Features use
only the current representation and event plus remaining episode budget.
Roll-in data from alternating fixed ranking policies include hard mixture
states, every fourth diagram state and terminal failed decisions. Deployment
reads the frozen JSON tree using the standard library.

This is an immediate-cost teacher, not an optimal sequential allocator.
Future work should model successful transition probability, conditional work
and future resource value separately, and test whether predicted avoided
work translates into improvements over fixed-high allocation. Hard-state
coverage is sparse and different routing changes visited states.

## Reproduce

Run beside STATE-13 through STATE-16 sources in the existing state13 directory
with Python 3.10+ and sklearn 1.8.0 for fitting:

    python -m unittest -q test_resource17 test_weighted_dd test_hybrid16
    python benchmark17.py train
    python benchmark17.py replay

The 128-event unbounded replay was interrupted after two full roots. For the
completed evaluation, use the frozen tree and run bounded17.py for every width
24/48/64, seed 173000/173001, and policy fixed_medium/fixed_high/escalate/learned:

    python bounded17.py --width 24 --seed 173000 --policy learned

Each fresh worker has a six-second wall timeout, including oracle audits and
checkpoint writes. A timeout retains the last durable checkpoint and marks
in-flight work unmeasured. No fresh worker timed out. Exact enumeration cap
4096; missing audits are not classified as passes. The fresh evaluation
uses 64 events rather than the interrupted replay's 128, and two roots per
width. These choices were made after the initial replay exceeded its time
limit. No held-out policy tuning, formal significance claim, real model
inference, BPD/VPD, Verifiers integration, or full repository suite.
