# FURL-STATE-11: compositional uncertain-state transitions

## General observability

For n role symbols, let mu be a distribution on the 2^n-1 nonempty
supports S. An accepted intersection by M maps S to S intersect M when
nonempty, and otherwise preserves S. Let y(M) be the ensuing uniform-support
role report. Its total mass inside M is exactly P(S intersects M). Thus
F(A)=P(S subset A)=1-sum_{i in complement A} y_i(complement A).
For A=all roles, F(A)=1 by normalization. For A=empty, F(A)=0.
Boolean-lattice Mobius inversion recovers mu(S) from F. This proves
observability of the full support simplex and sufficiency follows from
composition of its stochastic kernels. With arbitrary acceptance probabilities,
all simplex points are reachable via sequential uncertain replacements as
in STATE-10. Consequently 2^n-2 affine coordinates are necessary and
sufficient for exact affine predictive encodings. The theorem does not
rule out nonlinear approximate encodings, nor does it guarantee stable
inversion under noisy queries. A uniform cumulative error delta yields
per-support inversion error at most 2^|S| delta by the triangle inequality.
Fast zeta and Mobius transforms take O(n 2^n) arithmetic operations.

## Width-shared candidate head

A role's output membership under replacement is its proposed bit b; under
reset it is one; under intersection it is a*b if any overlap exists and a
otherwise. The sufficient local signature is (a,b,op,g), where g is global
existence of overlap. The combination a=b=1,g=0 is impossible. The remaining
seven bit/existence triples are feasible on nonempty supports at width <=4,
so 21 signatures across three operations exhaust arbitrary finite widths.
The network uses the same seven-feature MLP at every coordinate. Certifying
its thresholded predictions on all 21 signatures establishes exact candidate
transitions independent of width, conditional on exact discrete features.
No claim is made about learned detection of authority or overlap in language.

Train nine shared-head models on 661 of the 675 width-four transitions.
Withhold the 14 ordered complementary nonempty supports for intersection.
Compare local-only, normalized intersection count, and intersection existence.
All models receive local a,b,a*b and the one-hot operation; pooled input is
respectively zero, normalized count, or exact existence. The 289-parameter
heads use BCE, 400 AdamW steps, 128 rows per batch and 4x conflict sampling
weight. Audit the complete width 4/6/8 grids and all withheld rows. The
signature audit uses saved weights, not retraining. The existence feature is
privileged structural knowledge; the model learns the finite local map.

## Acceptance probability learning

Each synthetic record draws theta from Beta(2,3), then k successes among N
Bernoulli trials and one new Bernoulli outcome y. The oracle posterior
predictive is (k+2)/(N+5). Fit a raw MLP on (k/8,N/8) and a two-parameter
positive-pseudocount estimator (k+alpha)/(N+alpha+beta) with BCE on y only.
Train at N=1..8 for 400 steps, 256 independent records per step. Test on fresh
N=0,1..8,9..32,33..128 samples (20,000 each), reporting posterior MSE and
empirical Brier. The structured family contains the true generative model.
No inference about real-world trust or uncertain model identity is supported.

## Integrated gym and approximate compactification

Use a separately generated valid-authority bit (not inferred from text),
posterior r, random proposal, and replacement/intersection/reset operations.
Compare exact oracle kernels with certified learned candidates and learned
rates. Independently measure top-k truncation using exact rates: after every
step keep the k largest support probabilities and renormalize. This is a
separate approximation ablation, not a joint learned sparse model.

For any distribution p, discarding tail mass tau and renormalizing gives
TV distance exactly tau. Stochastic kernels contract TV, hence a trajectory
truncated at each step has TV error at most the sum of its own discarded
masses (cap at one). With imperfect acceptance, an additional |r-rhat|
per valid event bounds the kernel error when the candidate map is exact.
The implementation checks the relevant bound at every timestep on all
sampled trajectories. Dense tensor operations are used; the top-k occupancy
result is an approximation-quality experiment, not a measured memory or
speed improvement. A sparse implementation remains a next gate.

## Reproduction

From environments/furling_state_persistence/extensions/state11, with Python,
CPU PyTorch and NumPy:

    python compositional.py --save-dir . > compositional_receipt.json
    python certificate.py > certificate_receipt.json
    python uncertainty.py --save-dir . > uncertainty_receipt.json
    python stream.py > stream_receipt.json

The local evidence archive retains the actual state_dict weights and all
per-seed JSON receipts. These are public synthetic state-machine experiments;
no live language model, actual BPD/VPD, or Verifiers runtime is involved.
