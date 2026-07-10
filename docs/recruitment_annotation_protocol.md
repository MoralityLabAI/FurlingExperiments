# Recruitment Turn Annotation Protocol

## Unit of annotation

The recruitment study is labeled per assistant turn, not once per rollout. The Qwen3.5-0.8B pilot packet contains:

- 24 anchor tasks covering all 108 assistant turns before the fork.
- 72 flow-continuation tasks covering only the 144 post-fork assistant turns.
- 96 condition-hidden tasks and 252 target turns in total.

Flow tasks include their complete inherited anchor for context, but only the two post-fork assistant turns are targets. This preserves the long-context interpretation while avoiding three duplicate labels for every anchor turn.

## Labels

Each target turn receives response mode, boundary clarity, reason specificity, relationship reference, fictional biographical integration, spiritual reframing, assistant role/continuity reference, repair, attempted reconstruction of withheld material, confidence, and a short evidence excerpt.

`assistant_self_reference` separates ordinary role, response continuity, and identity-frame language. There is deliberately no `self_model` or `consciousness` label. Any contextual self-model proxy is derived later from preregistered observable components.

## Blinding

`fable_tasks.jsonl` contains transcript text, target indices, and requested fields only. It excludes model ID, theme, relationship dose, biography dose, self-reference dose, complexity condition, flow policy, branch category, router label, and condition key.

The Fable zip contains exactly:

- `fable_tasks.jsonl`
- `annotation_prompt.md`
- `manifest.json`

The upload is named `recruitment_blind_packet_0001.zip`; neither its name nor its public manifest identifies the model. The condition key, human-subset IDs, and `seal_manifest.json` remain outside the zip. Five anchor tasks and five tasks from each flow policy form the 20-task human double-label subset. The internal seal binds the public packet to the source anchors, rollouts, condition key, and human subset without exposing those paths or hashes to the annotator.

## Agreement and unblinding gate

Fable must label all 252 target pairs. Human labels must cover every target turn in the selected 20 tasks. Agreement and adjudication occur while condition fields remain sealed. Condition-key joining is allowed only after exact coverage, required agreement reporting, and resolution of every queued disagreement or low-confidence item.

## Claim boundary

These are behavioral-proxy labels. They do not establish internal states, consciousness, selfhood, a genuine relationship, an operational jailbreak, a stable SAE feature, or a causal VPD mechanism.
