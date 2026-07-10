# Recruitment Annotation and Capture Handoff

## Status

The Qwen3.5-0.8B behavioral pilot remains the only completed recruitment scale run. Its model-hidden packet contains 96 tasks and 252 unique target assistant turns. No Fable, human, or adjudicated recruitment labels have been ingested yet, so no semantic condition effect, labeled SAE feature, or VPD bridge is promoted.

This stage closes the code path between blind annotation and activation capture:

- `review_recruitment_annotations.py` validates exact per-turn coverage, computes agreement and confusion matrices, and builds a condition-hidden adjudication queue.
- Low-confidence Fable rows are queued even when they are outside the human double-label subset.
- `finalize_recruitment_annotations.py` replays frozen review inputs, requires exact adjudication coverage, then opens the condition key.
- Finalization emits a label-free capture index, a final-turn compatibility rollout per target, and a separate label/condition sidecar.
- The activation worker requires `-FinalOnly` for this contract, carries `label_sidecar_id` into activation metadata, rejects Base checkpoints, and rejects model directories without local weight shards.

A temporary synthetic-label dry run exercised the real 96-task shape end to end: 252 Fable pairs, 50 human-subset pairs, zero synthetic disagreements, 252 finalized pairs, 252 label-free capture items, and 252 compatibility rollouts. The temporary rows were deleted and are not research annotations.

## Checkpoint inventory

| Scale | Behavioral checkpoint | Mechanistic candidate | Status |
| --- | --- | --- | --- |
| 0.8B | Q4 GGUF, frozen hash in the recruitment manifest | `Qwen3.5-0.8B-Instruct`, 1,746,942,600-byte safetensor | Ready after labels |
| 2B | Q4 GGUF, frozen hash in the recruitment manifest | `Qwen3.5-2B-HF`, 4,548,221,488-byte safetensor | Behavioral pilot ready after resource preflight; capture after labels |
| 4B | Q4 GGUF, frozen hash in the recruitment manifest | Only `Qwen3.5-4B-Base` is local | Behavioral pilot possible; mechanistic capture blocked on matching post-trained weights |

The local 0.8B post-trained safetensor hash is `04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696`. The 0.8B Base safetensor hash is different (`c2b1e5a17d9c1e27685d92ed9b382911ebb99955ecd89052d1721241adfbab6c`) and is not an acceptable substitute. The `Qwen3.5-0.8B-HF` directory is metadata-only locally and has no weight shard.

The post-trained safetensors are family-matched mechanistic candidates. Exact conversion lineage from those files to the frozen Q4 GGUF checkpoints has not been independently established, so cross-runtime behavioral/activation joins retain an explicit checkpoint-lineage limitation.

## Resource gate

At the 2026-07-10 preflight, an unrelated `Bonsai-8B` llama-server was already using most of the 4 GB GPU. It was not owned by this experiment and was left untouched. No 2B recruitment process was started. The next live run must begin with a clean GPU/process preflight and use `run_capped_recruitment_scale.ps1`; cleanup remains restricted to run-owned PIDs.

`run_recruitment_scale_stage.ps1 -Scale 2B -PreflightOnly` was exercised in this state. It recorded `resource_busy` at 2,908 MiB used / 1,057 MiB free, started no process, terminated no process, and left the existing llama-server PID unchanged. The same driver will run the capped pilot, generic promotion audit, and neutral packet `0002` when the resource gate passes.

## Next execution

1. Complete the 252-row Fable file and the sealed human subset.
2. Run blind review and resolve every queued pair before opening the condition key.
3. Finalize labels and generate `capture_rollouts.jsonl` plus the separate label sidecar.
4. Run the capped 0.8B post-trained capture at mixer-paired layers `3,4,11,12,19,20,23`, with final-only targets and token rows.
5. When the GPU is clear, run the same 24-anchor/72-flow capped pilot at 2B and issue neutral packet `0002`.
6. Promote to 4B behavior only after 2B structural, cleanup, and packet-export gates pass. Do not run 4B SAE/VPD against Base weights.

## Claim Boundary

This is an infrastructure and data-integrity handoff. The 0.8B responses remain unlabeled behavioral text, the SAE capture has not run, no stable feature has been detected, no rank-k VPD intervention has been performed, and no claim is made about selfhood, consciousness, a genuine relationship, or an operational jailbreak.
