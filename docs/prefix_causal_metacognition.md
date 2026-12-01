# FURL-STATE-20: prefix-causal metacognition and ranking recall

## Decision objective

Freeze STATE-19's progressive shared-weight scorer. At depth d observe the
scores q_1,...,q_d, the current public memory state features, available actions,
and remaining event horizon. Let a_j be the highest-scoring eligible action of
ranking j. Let u_j be its normalized discounted policy-relative teacher return.
The incremental choice is to exit at d, exit using an earlier ranking j<=d
(recall arm only), or compute the next pass. With per-pass price c=.003,
maximize expected exit utility minus c times all passes executed. Sunk passes
remain charged if an earlier ranking is recalled. Under a perfect conditional
outcome model, backward induction solves this finite stopping/recall problem:

    V_d = max(max_{j<=d} E[u_j | I_d], E[V_{d+1} | I_d] - c)

where I_d contains only scores already computed; the continue term is absent
at the cap. Early-only uses j=d. For a fixed realized row, hindsight upper
bound is max_j(u_j-c*j); extra passes followed by recall cannot improve this
clairvoyant bound. This is an upper bound for first-choice utility over the
frozen rankings, not over every action or online retry sequence.

## Fitted controller

Collect eligible-action counterfactuals after a failed mandatory mixture-first
prefix (or directly from a diagram state). Each first action starts at the
same residual ledger, including mixture-attempt usage. Subsequent events use
fixed-high, with the residual episode balance; failure absorbs the suffix.
Labels use normalized discounted returns with gamma=.97 and STATE-19 utility
1[commit] - (.25/120000)*(ticks+250*mixture attempts). The offline teacher
observes up to eight future events, the deployed scorer observes only the
remaining length (capped at eight), current state and event. These labels
score a single first action, not the whole retry ranking. Training uses unique
available horizons among 1,2,4,8, with no claim of independent samples.

Fit separate backward ridge regressions (alpha 10, standardized features with
scale floor .1) at depths 4..1, predicting advantages over exiting with current
ranking. Earlier-ranking targets are their realized return difference. Continue
targets use the already fitted downstream policy on the training row, subtract
.003 per extra pass. This fitted recursion can be optimistic in sample and
is not an exact dynamic-programming solution for an unknown workload. The
features are normalized STATE-19 state features, requested horizon, six-bit
eligible-action mask, each observed six-score vector and eligible top-two gap.
At inference choose the maximum predicted advantage, including zero for the
current exit, preferring current on ties. Mask continuation at the cap.
Compute the tied latent update incrementally, never evaluating unseen depths
for the gate. Return the chosen full ranking and use the same STATE-17
certificate-gated retries. Recall saves a prior ranking but never refunds
compute. The common 512-pass episode ceiling is distinct from DD tick and
mixture caps. Neural computation, gate computation and DD ticks are separate
work units; no total-FLOP equivalence or optimality claim.

## Splits and reproduction

Initial collection: plan20.json, 40 events. Additional collection extra20.json,
64 events, selected after discovering low hard-state coverage. Separate root
seeds across train/validation/test. The paired generator is excluded from
fitting, but hard-state coverage in completed paired test collections is one
row. Two test collectors are incomplete; their partial labels are excluded.
The runtime test uses entirely separate roots 181000..181005, 48 events,
three stress and three paired roots. Root seed repeats across widths in some
training and validation groups, so per-state means are correlated. Random
control samples a fixed depth distribution estimated on validation recall
choices; it matches expected validation passes, not realized test compute.
All arms use the same cap, not equal measured total FLOPs. The fixed scorer
weights are from STATE-19's prior evidence archive (models19.json).

Run from the existing state13 directory; Python 3.13.5, NumPy and sklearn 1.8.0
for fitting, stdlib inference. Obtain models19.json from the evidence bundle
and unpack model18.json.gz to model18.json for STATE-18. Use plan20.json and
extra20.json to invoke collect20.py WIDTH SEED LENGTH FAMILY SPLIT. The initial
batch uses a 20 s subprocess timeout, the longer sweep was interrupted and
remaining test roots were attempted with 10 s deadlines. Keep incomplete
receipts separate. Then run:

    python train20.py
    python -m unittest -q test_meta20 test_recursive19 test_voc18 test_resource17 test_weighted_dd test_hybrid16
    for i in 0 1 2 3 4 5; do python eval20.py group "$i"; done

The evidence archive includes actual gate and prior scorer JSON, all collection
receipts including incomplete ones, plans and evaluation receipts. The primary
result is null relative to fixed shallow inference. The controller does not
learn BPD/VPD, a live LLM, or a general self-model. The full repository suite
was not run; time and allocation counters do not enforce total process RSS.
