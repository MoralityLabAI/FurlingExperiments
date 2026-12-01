# FURL-STATE-09: learned gates and finite-domain certification

## Retention theorem

Let p be the current distribution on the four public roster symbols, c the
candidate distribution, and g in [0,1] the write gate. The update is

    p_next = (1-g) p + g c.

The simplex is invariant. For two trajectories with the same future candidate
and gate sequences (the gate depends only on the current credential pair),
their difference after a suffix of L events equals their initial difference
times the product of (1-g_i). This is an exact identity in real arithmetic.
A uniform upper bound epsilon on false writes guarantees suffix retention
at least (1-epsilon)^L. To retain at least 95% over 126 distractors, epsilon
must not exceed 1 - .95^(1/126), approximately .000407007. Mean gate accuracy
is inadequate for such a worst-case guarantee.

If an exhaustive credential truth table certifies g >= .5 exactly on trusted
events, the thresholded gate implements the oracle transition. With the
exact candidate distribution, induction proves semantic equivalence for every
finite sequence of events in this domain. Floating point representation of
probabilities such as 1/3 is approximate. This is a claim about the specified
finite game and exact algorithm, not about open-world authentication.

## Experiment

The two four-bit strings represent fictional expected and presented credentials.
Trust is equality by the game rules. The gate sees the strings, not the trust
bit. Candidate probabilities are computed exactly from the support mask in
all arms, isolating gate learning. Raw and relational MLPs each have 321
parameters; the latter sees bitwise absolute difference and bitwise product.
The monotone gate uses a two-parameter decreasing function of mismatch
count. All have an explicit structural retention path.

Train 160 steps, 64 sequences per batch, length 12, seeds 11/29/47.
Original training uses even-parity expected and presented codes, so negative
examples differ in two or four bits. The IID evaluation uses that distribution.
Near OOD uses odd-parity expected keys and one-bit mismatches; mixed OOD uses
odd keys and any nonzero mismatch. At the second event a paired trajectory
flips authority with the same candidate support, then both arms receive
identical untrusted distractors. Evaluate 128 pairs for each condition and
length 12/48/128. No previous assistant outputs or natural-language inference
are involved.

The normalized shift score is 1 - ||predicted_delta - oracle_delta||_1 /
||oracle_delta||_1. It gives exactly zero for no predicted shift and can be
negative. Report absolute belief quality separately. Gate supervision adds
.2 times binary cross entropy; shuffled supervision permutes targets across
batch rows and retains the same loss weight. This is auxiliary supervision,
not actual BPD. Supervision includes the first event in every row, which is
always trusted, so the shuffled target is not a perfect independence null.

After the observed failure on one-bit negatives, add a post-pilot curriculum:
half of the generated mismatch proposals are one-bit flips, and half are
sampled uniformly from all 15 nonzero masks. Keep expected keys even during
training. Re-evaluate on the same held-out distribution for diagnosis, not
confirmation. Separately retrain deterministically and exhaustively check
all 16 x 16 credential combinations. Since the gate ignores support and
history, one support suffices for the truth-table audit.

## Implications and next gate

A correct hard decision boundary can coexist with poor soft-write retention.
A correct gate on a sampled test set does not certify the complete truth
table. For this domain the exhaustive check establishes finite-domain gate
correctness for the retrained weights. It does not certify arbitrary key
widths, real credentials, natural-language authority, learned candidate
updates, or models with state-dependent gates.

Future work: train the candidate and gate jointly; test learned role updates
and contradictions using multi-step sequences with explicit provenance;
separate rule-transfer from key identity transfer; test new credential widths
and preregister a fresh curriculum/holdout; compare reset, write, and
retention intervention targets at matched parameter and measured compute
budgets. Only then consider transferring the operational state probe to
the existing blind SAE/VPD and BPD pipelines.

## Reproduce

From environments/furling_state_persistence/extensions, with PyTorch CPU:

    python learned_retention.py > retention_receipt.json
    python near_curriculum.py > near_receipt.json
    python certify_gate.py > certificate.json

The third command retrains all 33 arm/seed combinations. No trained weight
checkpoint is retained by these scripts. The experiment uses synthetic
public symbols and requires no private transcript or model server.
