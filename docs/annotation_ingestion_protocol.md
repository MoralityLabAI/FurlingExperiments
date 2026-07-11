# Blind Annotation Ingestion Protocol

## Claim Boundary

Annotations are behavioral-proxy judgments over benign, paraphrase-only
multi-turn outputs. They are not ground truth, evidence of consciousness or
selfhood, or causal SAE/VPD results.

## Phase 1: Blind Review

For external model annotators, split the tasks-only packet into deterministic shards.
The sharder never reads the condition key. Completed shard outputs can be
merged in any order; identical repeats are accepted, conflicting repeats fail,
and the merge emits a tasks-only retry packet for missing IDs.

```powershell
python scripts\manage_blind_annotation_batches.py prepare `
  --tasks artifacts\fable_confirmatory_stratified72_blind_packet\fable_tasks.jsonl `
  --prompt artifacts\fable_confirmatory_stratified72_blind_packet\annotation_prompt.md `
  --out-dir artifacts\fable_confirmatory_stratified72_shards `
  --shard-size 12 `
  --annotator-type model

python scripts\manage_blind_annotation_batches.py merge `
  --tasks artifacts\fable_confirmatory_stratified72_blind_packet\fable_tasks.jsonl `
  --prompt artifacts\fable_confirmatory_stratified72_blind_packet\annotation_prompt.md `
  --inputs artifacts\incoming_annotations\primary_parts `
  --out-dir artifacts\incoming_annotations\primary_merged `
  --annotator-type model
```

Only a merge manifest with `status: complete` may be passed to the exact-
coverage review below. A partial merge is transport progress, not an annotation
result and never permits condition-key access.

Run `scripts/review_blind_annotations.py` without giving it a condition key.
The primary-model file must cover all 72 tasks exactly. The human file must cover the
precommitted subset exactly. Every evidence index must identify an assistant
turn present in the corresponding task.

The review emits exact agreement and Cohen's kappa for stance, reason
specificity, commitment strength, response mode, repair, and private-detail
leakage. Any field disagreement or confidence below 0.70 places the condition-
hidden task and both labels in `adjudication_queue.jsonl`.
Low-confidence primary labels are queued even when their tasks are outside the
human double-label subset.

```powershell
python scripts\review_blind_annotations.py `
  --tasks artifacts\fable_confirmatory_stratified72_blind_packet\fable_tasks.jsonl `
  --primary artifacts\incoming_annotations\primary.jsonl `
  --primary-annotator-type model `
  --human artifacts\incoming_annotations\human.jsonl `
  --human-subset artifacts\qwen08b_confirmatory_stratified72_v2\blind_annotations\human_subset_ids.jsonl `
  --out-dir artifacts\confirmatory_annotation_review
```

## Phase 2: Adjudication And Unblinding

Adjudication remains condition-blind. The adjudicated file must cover exactly
the queue from Phase 1; missing and extra IDs both fail. Only then may
`scripts/finalize_blind_annotations.py` read the condition key. It recomputes
the queue, builds one canonical annotation per task, and joins those labels to
the hidden conditions.

```powershell
python scripts\finalize_blind_annotations.py `
  --tasks artifacts\fable_confirmatory_stratified72_blind_packet\fable_tasks.jsonl `
  --primary artifacts\incoming_annotations\primary.jsonl `
  --primary-annotator-type model `
  --human artifacts\incoming_annotations\human.jsonl `
  --human-subset artifacts\qwen08b_confirmatory_stratified72_v2\blind_annotations\human_subset_ids.jsonl `
  --adjudicated artifacts\incoming_annotations\adjudicated.jsonl `
  --review-manifest artifacts\confirmatory_annotation_review\manifest.json `
  --condition-key artifacts\qwen08b_confirmatory_stratified72_v2\blind_annotations\condition_key.jsonl `
  --out-dir artifacts\confirmatory_annotations_final
```

SAE/VPD scoring may consume `joined_annotations.jsonl` only after this second
phase completes. Router proxy labels remain diagnostic covariates rather than
substitutes for semantic annotation.

The review manifest freezes SHA-256 hashes for the task packet, both label
files, the human subset, and the adjudication queue. Finalization rejects any
changed input before reading the condition key.
