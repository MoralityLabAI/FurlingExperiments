# FURL-STATE-22: evidence-acquiring action-value refinement

## Read-only diagnostics

The first pass inspects the current representation, not future events. On a
weighted DD it traverses each reachable node once, reporting level widths,
mask-affected widths, branch and distinct-child fractions, excluded-bit span,
order gaps and maximum denominator bit length. Mixtures have analogous
factor-cell summaries (including a local merge-pressure proxy); trained
scorers are restricted to DD states. The second pass computes exact rational
probabilities of miss (S intersect M empty), subset (S contained in M), and
point equality (S=M), plus expected number of bits outside M. A bottom-up
memoized DD recursion computes these statistics in one node visit per node.
Mixture factors multiply the local event probabilities within each component
and average over the component weights. Reset uses M=full. Each inspected
node or factor atom charges one read, including incomplete probes. The shared
per-event read cap is 8192 and the episode cap is 100000. On cap failure the
availability flag is zero and no exact proof is returned. Read counts do not
meter all arithmetic, traversal bookkeeping, feature processing or RSS;
DD ticks and neural passes are separate counters.

## Identity certificate and a general approximate-skip bound

The accepted intersection maps each nonempty S to S intersect M if nonempty,
and otherwise retains S. Thus it changes S precisely on the event that S
hits M and is not a subset of M. The miss and subset events are disjoint
because S is nonempty. The probability of change under the represented law q
is therefore 1-P_q(miss)-P_q(subset). For replacement/reset the corresponding
quantity is 1-P_q(S=M), with M=full for reset. If change=0, the oracle kernel
K applied to q equals q exactly for every acceptance rate r. The proof is
computed afresh for the actual input state and event; a caller-provided
floating point prediction cannot authorize a skip. Commit a copy with turn
advanced and inherited TV certificate multiplied by c, where c=1-r for
replacement/reset and c=1 for intersection. No representation update is
required, even when the DD construction ledger has zero remaining ticks.
An independent read budget is still required.

More generally, couple the old support and the accepted/rejected update.
They differ with probability r P_q(change). Hence TV(qK,q) <= r P_q(change).
If TV(mu,q)<=B, contraction and the triangle inequality give
TV(mu K,q)<=c B+r P_q(change). A future approximate-skip action can consume
this additional certified error only when the remaining TV budget permits.
STATE-22 implements exact identity only, not the approximate action.

## Matched learning experiment

Reconstruct all 130 archived STATE-21 controlled states, checking their
coarse features and prefix lengths against archived rows. They retain their
original train/validation/test split; prior test states are diagnostic only.
Generate 108 new matched pairs (216 states) at widths 16/24/32, with root
ranges in collect22.py. Each pair shares the same state, event type, rate,
budget and mask cardinality; one mask removes known absent bits, the other
removes uncertain bits. Coarse STATE-17 features are identical within each
pair. Two shared two-event suffixes follow the first proposal. All six first
actions see the same suffixes and fixed-high continuation, residual ledger,
and normalized discounted utility from STATE-19. The first actions and
prefixes are checked against exact enumeration; the later suffix uses the
existing certificate. A deterministic scorer using only the common coarse
features must rank each pair identically. The lower bound on average
first-choice regret for that pair is (max y_A + max y_B - max_j(y_Aj+y_Bj))/2.
The bound is small for the new labels, so an information alias does not
necessarily entail a meaningful action-value disadvantage.

Freeze the STATE-19 progressive scorer at one pass. Train a shared residual
MLP (1702 parameters, 46 input, 32 hidden, 6 output, tanh). At stage one
append the structural packet with availability flag; stage two additionally
receives the exact-statistics packet. Unseen stage-two entries are zero at
stage one. Matched blind controls zero the packets; shuffled controls permute
whole packets within each split, fixture family and width (independent random
permutations at test). Both use the same architecture and stage flag. Training
uses 400 AdamW steps, lr .003, weight decay .01, three seeds 11/29/47, one
Torch thread, detached preceding scores, equal stage losses of value MSE
plus .2 expected regret under softmax(q/.1). Augment training with horizons
1,2 and full horizon; not independent samples. All neural arms share a
512-pass cap counting the base and correction passes. Runtime uses seed 11
and only applies trained corrections to DD states; hard mixture states use
the frozen scorer. The identity arm computes the probability diagnostic first
and reuses it if the exact shortcut is unavailable. All commits still pass
the inherited certificate. No learned policy can authorize a false identity.

## Reproduction

From the existing state13 directory, use the STATE-21 archive's models19.json,
model18.json, fixtures21_{train,validation,test}.json and challenge21 files.
Use Python 3.13.5 and CPU PyTorch 2.10.0 for training; inference is stdlib.

    for s in train validation test; do python collect22.py "$s"; done
    python train22.py
    python -m unittest -q test_probe22 test_refine21 test_meta20 test_recursive19 test_voc18 test_resource17 test_weighted_dd test_hybrid16
    python eval22.py all
    python identity22.py

The full evidence archive supplies dependencies, frozen models, raw data and
all receipts. Runtime roots 192000..192005 are declared in eval22.py, with
48 events and budgets 80000/150000/1500000. Eight policies, three concurrent
workers, 12 s watchdog, oracle cap 4096. The identity diagnostic is a separate
constructed suite: 12 distinct width/seed laws with 4096 supports, three
budgets (0,32,128), two matched masks per budget, 72 conditions. Existing
proposals are tried independently under the same DD cap. These are not
independent laws across budget levels. Separate probe timing is descriptive.
The learned diagnostic acquisition effect is inconclusive; the exact proof
is a constructive new route, not an empirical claim about real selfhood.
No total compute matching, live LLM, BPD/VPD or full repository tests.
