# FURL-STATE-10: predictive compactification with uncertain records

## Oracle

The latent state is a nonempty subset of four fictional roster symbols. For each
of the 15 supports s, the reported role distribution is uniform on s. Let mu
be a row vector on the 15 supports and P the 15-by-4 uniform-support projection.
An event proposes a nonempty mask m and one of three deterministic operations:
replace by m; intersect with m (if empty, retain s); reset to all four symbols.
The empty-intersection convention is a game rule, not a universal rule for belief
revision. Each operation induces a row-stochastic one-hot transition matrix T.
Authority is equality of two fictional four-bit codes; r in [0,1] is the given
conditional acceptance probability. The oracle update is

    mu_next = mu ((1-g) I + g T),   g = r * 1[expected == presented].

The acceptance uncertainty is independent of the latent state by construction.
The projected report is mu P. Every update preserves the probability simplex.
The experiment supplies r; it does not estimate real-world authority uncertainty.

## Exact observable-state theorem

The projection mu P is insufficient. Equal mixture of singleton supports 1 and
2 and the point mass on support 3 both report (1/2,1/2,0,0). After an accepted
intersection with support 1, the former still reports (1/2,1/2,0,0); the latter
reports (1,0,0,0).

Form a 64-by-15 matrix with four current query rows and four query rows after
each of the 15 fully accepted intersection events. exact_observability.py
performs rational Gaussian elimination and finds rank 15, with 15 independent
rows identified in its receipt. Consequently these observable queries separate
all distributions on supports. Equality of mu implies equality of all future
query responses by induction. Thus mu is an exact sufficient predictive state,
with 14 independent simplex coordinates. The rank supplies a lower bound of
14 affine coordinates for a lossless affine encoding of the full simplex;
no claim is made about arbitrary discontinuous codes or finite precision.
With unrestricted r, every distribution is reachable: start at its first
positive-weight support and replace successively with each other support,
accepting with its weight divided by the cumulative weight. Induction yields
the desired normalized mixture. The sampled curriculum uses discrete r values.

## Approximate transition stability

A stochastic kernel contracts total variation. Let K=(1-g)I+gT and
Khat=(1-ghat)I+ghat That; row error e=max_s TV(T[s],That[s]). Then

    max_s TV(K[s],Khat[s]) <= |g-ghat| + min(g,ghat)*e.

This follows by separating common acceptance mass from the unmatched mass.
By telescoping and TV contraction, accumulated state error is at most the
initial error plus the sum of these row-error bounds (capped at one).
For a rejected record, the oracle is identity; a hard rejection causes no
state error, while a soft false write adds at most its write probability.
If the equality truth table and every local deterministic transition are
correct, using thresholded authority and argmax transitions gives exact
oracle kernels for every r and every history in this finite domain. The
certificate concerns the fitted decision tables, with numerical tolerance
needed in floating-point implementations.

## Gym and methodology

joint_state.py trains both the equality gate and the candidate transition
MLP through a recurrent distribution update. Training uses 12 events, even
parity expected codes, and acceptance probabilities 0,.25,.5,.75,1. Evaluation
uses odd parity expected codes, one-bit or arbitrary nonzero mismatches,
intermediate acceptance probabilities and 12/48/128 events. Paired histories
flip authority at one replacement, then share a fully rejected suffix.
Independent streams exercise intersection, contradiction and reset as well.
All arms share parameter count; full-state supervision is privileged oracle
supervision and marginal-only supervision is a deliberately weaker objective.
The shuffled auxiliary target is a row-roll control, not an independence null.
The original auxiliary loss supervises local transitions at sampled event
types for every possible prior support, plus the authority decision.

The post-pilot repair increases local supervision to the full table with 5x
weight on empty intersections. The bit head uses explicit elementwise
intersection inputs and four logits, defining a categorical distribution
on the 15 nonempty masks. Flat and bit heads both learn the transition table.
These repairs are exploratory and intentionally expose all local transition
labels; table coverage is a verification result, not held-out rule learning.

## Reproduce

Run from environments/furling_state_persistence/extensions with CPU PyTorch:

    python exact_observability.py
    python joint_state.py --steps 240 > receipt.json
    python conflict_repair.py --steps 320 > repair_receipt.json

Each model runs on a single Torch thread; seeds are 11,29,47. JSON receipts
include per-seed scores and exact-table counts. No trained weights are saved.
No language model, actual BPD, VPD, or SAE intervention is involved.
