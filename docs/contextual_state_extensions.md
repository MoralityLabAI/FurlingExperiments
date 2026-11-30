# FURL-STATE-02–08: operational state, compression, and interventions

This extension is independent of live transcript or model endpoints. All inputs
describe fictional public roster records. A role is a symbol in a bounded
game, not an identity claim about the assistant.

## STATE-02/03: answer-free replay and surface transfer

Give the whole public log to the model in a single user message. Hold the
initial and final queries, option masks, distractor sequence, and update
position fixed in each counterfactual pair; flip only the authority marker
of one event. No assistant answer appears in the log. Test new authority
markers on separate topic groups. The public instructions define each marker;
this is transfer of a rule to new wording, not inference of unknown authority.
Topic and wording changes are confounded in this small V2 design; a future
crossed design should vary them independently. The 576 cases use 8/24/48
events, with 288 discovery, 144 validation and 144 confirmation cases.
The confirmation flag is only an execution guard; these public templates
are not a secret prospective test set. No confirmation model responses were
collected. Structured cases and prompts were tested locally.

Use the replay export and offline scorer to qualify a language model with
frozen model/checkpoint and decoding provenance. Packet IDs are for the runner,
not the model. Missing or malformed rows count as zero in the primary
all-episode and all-pair scores. The valid-only pair metric is descriptive.
This runner does not provide an authenticated model identity or launch a server.

## STATE-04: minimal deterministic sufficient state

The support state K is a nonempty subset of four roles. The 30-event alphabet
contains trusted and untrusted versions of each nonempty subset. A trusted
event maps every K to the event's support; an untrusted event is the identity.
Every support is reachable in one event. Distinct supports yield distinct
oracle probability vectors, so the current query distinguishes them. By
induction over continuations, equality of K implies equality of every future
oracle output. The 15 support classes are therefore exactly the
right-congruence classes for this deterministic transducer with a query at
each step. Four bits suffice and are necessary for a fixed-width exact
state code. This does not prove that an LLM uses such a code.

The composition checks exercise 450 state-event and 13,500 two-event
combinations; all 105 unordered distinct state pairs are distinguished.

## STATE-05/06: synthetic mechanistic checks

Train small recurrent trackers on public structured event vectors. Fit ridge
probes using separate 12-event discovery data and evaluate on 48-event paired
data with a long post-update gap. Compare shuffled-label and final-cue
baselines. Independently train three 64-feature top-8 SAEs on a single
baseline tracker's discovery activations, match mutual decoder neighbors at
cosine >= .8 and activation correlation >= .7 on held-out activations.
Reconstruction alone never authorizes semantic claims.

At the final hidden state, compare a complete counterfactual hidden-state
swap with the rank-1/2/3 orthogonal projection of that state difference onto
the discovery probe's left-singular subspace. Use 16 random subspaces with
per-example matched patch norm per rank. This is a toy activation patch,
not parameter decomposition. Require a meaningful total-swap effect before
interpreting partial patches. Require specificity and unrelated-task
preservation before any eventual real intervention; these are untested here.
The positive control is hard-gated after the initial null result; it is
exploratory, not a preregistered confirmation.

## STATE-07/08: controlled architecture and auxiliary losses

Compare tied versus untied two-pass recurrent refinement with equal width,
depth, optimizer steps and data. Parameter counts differ; neither actual
FLOPs nor wall-time equality is established. Compare ordinary training,
fixed hidden-coordinate supervision against true support, and shuffled
support supervision. The latter two add the same loss weight and use the
same parameter count. This is mechanistic auxiliary supervision inspired
by BPD, not actual BPD. Train three independent model seeds per arm. A
post-pilot long-gap curriculum uses paired batches; a hard-gated positive
control uses the known authority bit to choose between a candidate update
and exact identity. Use held-out 12/24/48-event paired sequences for all arms.

## Next gate: live and prospective

1. Export discovery tasks and run frozen local LLMs; audit complete receipts.
2. Cross topic, wording, update lag, and surface order on genuinely new
   privately held-out families; compare a deterministic text parser.
3. Build an exact-prefix multi-turn counterpart using the existing v1
   Verifiers harness. The single-turn replay adapter already runs offline;
   no live Verifiers qualification has been performed.
4. Fit a learned retention gate without the hard-coded trust transition;
   compare learned and oracle gates on ambiguous and conflicting evidence.
5. Require behavior above the zero-shift control before real SAE training,
   intervention or BPD. Use the repository's existing blind promotion and
   rank-k VPD protocols. Do not train on the confirmation set.

The toy tasks provide formal and experimental evidence about roster belief
tracking only. They do not establish selfhood, consciousness, a relationship,
a jailbreak mechanism, or a live-model causal feature.
