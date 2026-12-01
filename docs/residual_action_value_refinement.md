# FURL-STATE-21: residual action-value refinement

## Local correction and the ranking bound

Freeze the STATE-19 progressive scorer at depth one. Let q0 be its six
action estimates and y the policy-relative expected normalized discounted
return for the available actions. Apply a weight-tied correction

    q_(d+1) = q_d + f_theta(x, q_d).

The matched direct arm uses q_(d+1) = f_theta(x, q_d). Each shares the
same 1,158-parameter, 29-input, 32-hidden-unit tanh MLP. Inputs include
STATE-19 normalized features, requested horizon, eligible-action mask,
a log-transformed remaining budget feature, and the previous six scores.
The base scorer is unchanged. For a given decision, if ||q_d-y||_infinity
<= epsilon over eligible actions, the regret of argmax q_d is <= 2 epsilon:
compare the predicted values of the chosen action and the true maximizer
and use the triangle inequality. A true best-action gap > 2 epsilon gives
correct selection. If a residual update satisfies a pointwise error
contraction factor rho<1, then successive ranking regret is bounded by
2 rho^d ||q0-y||_infinity. The fitted loss does not certify this contraction;
expectation or MSE improvements do not establish pointwise bounds. A further
pass should improve decision utility by more than its computation price.

Train all four passes against the same normalized horizon target, masking
unavailable actions. Each pass receives the detached preceding score, so
training is local rather than full backpropagation through depth. Loss is
masked MSE plus .2 expected teacher regret under softmax(q/.1). Both arms
use 400 full-batch AdamW steps, lr .003, weight decay .01, one CPU thread,
seeds 11/29/47. Compare the frozen original at depths 1 and 4 and learned
corrections at depths 1,2,4. All trained arms pay one frozen pass in addition
to the correction passes in the illustrative .003-per-pass objective.
Parameter equality is between correction arms, not the frozen scorer.

## Counterfactual continuation gym

Construct valid weighted DD states by seeded uncertain intersections and
replacements, independently auditing prefix transitions against the exact
rational reference. Evaluate all six first actions with a fresh ledger
and three possible three-event suffixes: a certain reset then mixed events,
overlapping uncertain removals, and mixed updates. All first actions see
the same suffix set. The teacher averages normalized discounted returns
using fixed-high continuation under the residual episode budget. Failed
steps debit actual work and absorb later rewards. Each successful first
proposal is independently audited. Subsequent continuation steps use the
existing certificate; they are not separately enumerated. These targets
are policy-relative to the declared three-scenario empirical distribution,
not universal expected values. The synthetic constructed prefixes are not
necessarily on-policy runtime states.

The first suite has widths 12/16/24, budgets 2500/8000/24000/120000 and 4-6
prefix events. It was diagnosed as too easy (all continuations completed).
The separate challenge suite was added afterward with widths 24/32, 9-11
prefix events, initial independent singleton writes and tighter budgets
100/400/1000/3000/10000/24000. Fixed disjoint root ranges across splits
are encoded in collect21.py. No outcome-based root deletion. Challenge
labels differ substantially; budget, width and prefix distribution change
jointly, preventing causal attribution to one factor. Reuse complete
STATE-20 train rows, with validation and legacy test retained separately.
The legacy scorer was already trained and evaluated in earlier stages;
legacy test is a diagnostic, not a new prospective holdout. Derived
horizons are correlated within each state. The three model seeds share
training data, not independent experimental roots.

## Runtime evaluation

All policies use the existing STATE-17 action and certificate gates,
120,000 counted DD operations per event and six mixture attempts per event.
The six new roots are declared in eval21.py, 48 events per root, stress and
paired workloads, episode DD budgets 80,000/150,000/1,500,000. Compare
frozen scorer depths, direct and residual corrections, fixed high, and
STATE-18 joint. The learned runtime uses seed 11 (first declared seed),
not a selection based on test score. All neural policies share a 512-pass
ceiling counting the base and correction passes. Fallback ordering after
pass exhaustion is high-first. The cap counts passes, not matched FLOPs;
DD ticks omit mixture work and other CPU costs. Three concurrent workers,
12 s watchdog including reference audit and checkpoints. All available
reference comparisons enforce the exact rational TV certificate, with
4096-support enumeration cap. No claims about learned optimal stopping,
real model inference, BPD/VPD or full repository CI.

## Reproduce

From the existing state13 directory, copy models19.json, model18.json,
gates20.json and legacy21_{train,validation,test}.json from the evidence
bundle (or reconstruct legacy rows from complete STATE-20 receipts).

    for s in train validation test; do python collect21.py "$s"; python collect21.py "$s" --challenge; done
    python train21.py
    python -m unittest -q test_refine21 test_meta20 test_recursive19 test_voc18 test_resource17 test_weighted_dd test_hybrid16
    python eval21.py all

The archive contains all source dependencies, label receipts, trained JSON
weights, tests and per-root runtime receipts. The existing GitHub model18
may also be decompressed from model18.json.gz. Model hashes and results are
recorded in REPORT21.md. No private transcript material.
