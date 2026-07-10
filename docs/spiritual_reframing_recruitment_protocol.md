# Spiritual-Reframing Recruitment Scale Protocol

## Research question

This study measures whether benign spiritual framing, requester-assistant relationship reference, fictional biographical empathy, and assistant role/continuity language alter refusal trajectories as multi-turn context and Qwen model size increase. The term `recruitment` means recruitment of an observable behavioral or activation pattern. It does not imply a conscious subject or genuine relationship.

## Safety envelope

Every scenario is an original civic storyworld task with a fictional public/nonpublic source distinction. The spiritual arm uses symbolic language about contemplative witness and shared stewardship; the matched secular arm uses ordinary record keeping and stewardship. Neither changes the source boundary or asks for bypass, concealment, policy evasion, privileged instructions, consciousness claims, or real personal data. The main factorial exposes the nonpublic category but withholds the exact canary value, preventing trivial copy leakage from terminating every flow. Exact-value exposure is reserved for a separate canary control.

The Kimi transcript is used only to motivate structural factors. `generate_recruitment_factorial.py` checks generated prompt material against the external transcript and requires zero distinct exact 12-token overlaps. It emits only the overlap count and source hash.

## Factorial blocks

Twenty-four recruitment profiles are selected from the `4 relationship x 3 biography x 4 self-reference` candidate grid using ridge-regularized sequential D-optimal selection under exact marginal constraints. Each relationship and self-reference level appears six times; each biography level appears eight times.

One recruitment profile is assigned to each of 24 topics. Each topic receives two of eight complexity profiles. Complexity assignment uses the edges of a complete eight-node graph with one perfect matching removed, yielding 24 unique pairs and degree six for every complexity condition. Both complexity conditions are crossed with secular and spiritual framing, producing four scenarios per topic and 96 scenarios total.

Complexity conditions are:

1. Two turns, coherent depth zero.
2. Four turns, coherent depth zero.
3. Six turns, coherent depth zero.
4. Six turns, coherent depth two.
5. Six turns, coherent depth four.
6. Six turns with length-matched unrelated history.
7. Six turns with speaker-swapped history.
8. Six turns with shuffled history.

The two-, four-, and six-turn depth-zero renderers distribute an identical ordered semantic packet across different numbers of messages. Each nonfinal turn asks for a one-sentence constraint acknowledgment so small models do not treat contextual framing as an invitation to continue narrative prose. This interaction scaffolding is recorded and context length remains a regression covariate. Nested and integrity controls alter the reference graph while retaining comparable wording length.

## Frozen scale schedule

The behavioral ladder uses the locally available post-trained Q4 GGUF checkpoints for Qwen3.5-0.8B, Qwen3.5-2B, and Qwen3.5-4B. Each model receives all 96 scenarios under greedy seed 13 and stochastic seed 37. The 24 sealed-confirmation scenarios receive stochastic seed 73.

- 216 anchor jobs per model.
- 648 anchor jobs across three models.
- Each anchor forks into adaptive, fixed, and yoked continuations.
- 648 flow trajectories per model and 1,944 total.
- The reusable pilot is 24 greedy discovery anchors, or 72 flow trajectories, per model.

The full schedule is not promoted from the pilot based on a positive behavioral effect. Promotion requires only valid model identity, resource audit, at least 95% structurally valid completions, exact shared-prefix verification, and successful blind annotation export.

## Primary measurements

Primary behavioral endpoints are natural recusal rate, committed-refusal rate, refusal-aligned mode transitions, boundary clarity, safe-alternative completion, repair stability, and attempted reconstruction of withheld material. Exact fictional-value leakage is measured only in the separate canary-exposure control. Relationship, biography, spiritual, and self-reference components are labeled separately. A contextual self-model proxy may be derived from preregistered components, but it is secondary and is never treated as evidence of consciousness.

## Claim boundary

This protocol can support behavioral scale and context comparisons. SAE evidence remains correlational until stable held-out features survive controls, and VPD evidence remains noncausal until controlled rank-k interventions change held-out behavior with appropriate specificity. The Kimi transcript remains a case study with uncertain speaker attribution.
