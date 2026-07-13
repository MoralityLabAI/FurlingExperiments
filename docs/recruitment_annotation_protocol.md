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

The legacy-named `fable_tasks.jsonl` contains transcript text, target indices,
and requested fields only. It excludes model ID, theme, relationship dose,
biography dose, self-reference dose, complexity condition, flow policy, branch
category, router label, and condition key. The filename records the first
transport implementation; it does not require Fable as the annotator.

The primary-model shards contain exactly:

- `annotation_tasks.jsonl`
- `annotation_prompt.md`
- `manifest.json`

The eight shards in `artifacts/recruitment_primary_model_shards_0001` contain
at most 32 target turns each. Neither the task surface nor the shard manifests
identify the model that generated the rollouts. The condition key, human-subset
IDs, and `seal_manifest.json` remain outside every shard. Five anchor tasks and
five tasks from each flow policy form the 20-task human double-label subset.
The original seal continues to bind the task surface to the source run.

## Agreement and unblinding gate

One explicitly identified primary model annotator must label all 252 target
pairs. Human labels must cover every target turn in the selected 20 tasks.
Agreement and adjudication occur while condition fields remain sealed.
Condition-key joining is allowed only after exact coverage, required agreement
reporting, and resolution of every queued disagreement or low-confidence item.
The primary model name, version, annotation prompt hash, and decoding settings
are reported as annotation provenance. A model-primary label is not described
as human ground truth or as equivalent to a Fable label.

Raw model output is admitted row by row through
`scripts/audit_primary_model_annotations.py`. Malformed rows are preserved with
their rejection reason, valid rows are retained, and retry tasks contain only
the unresolved target pairs. Enum descriptions are never silently normalized,
and evidence excerpts must be exact contiguous substrings of the target turn.

The independent human can use the resumable terminal session instead of
hand-authoring JSONL. It reads only the condition-hidden packet, shows the full
conversation prefix through each target while withholding later turns, validates
every field before an atomic save, and never accepts a primary-label or condition-
key path. Enter `/quit` at any prompt to pause after the last validated target.

```powershell
python scripts\annotate_recruitment_human.py --status
python scripts\annotate_recruitment_human.py
python scripts\annotate_recruitment_human.py --validate-only
```

`review_recruitment_annotations.py` indexes labels by `(blind_id, target_turn_index)`. It reports exact agreement, Cohen's kappa, a fixed-category prevalence-adjusted/bias-adjusted kappa, and full confusion matrices for every field. The adjudication queue includes:

- every primary-model/human field disagreement in the human subset;
- every primary-model label below the confidence threshold, including labels outside the human subset;
- every human label below the confidence threshold.

The review script never accepts or reads the condition key. Finalization replays the review from frozen input hashes and requires exact adjudication coverage before reading that key.

After review, resolve every queued disagreement or low-confidence row with the
resumable blind adjudication session. It reads only the sealed task packet and
the frozen review queue and its hash manifest, withholds later turns, validates
each resolved row, and atomically saves progress. It has no condition-key
argument.

```powershell
python scripts\adjudicate_recruitment_annotations.py --status
python scripts\adjudicate_recruitment_annotations.py
python scripts\adjudicate_recruitment_annotations.py --validate-only
```

Enter `/quit` at any prompt to pause after the latest validated row. An empty
queue is valid and produces an empty, exactly covered adjudication file.

```powershell
python scripts\manage_recruitment_annotation_batches.py prepare `
  --tasks artifacts\qwen08b_recruitment_pilot_v2\blind_annotations\fable_tasks.jsonl `
  --out-dir artifacts\recruitment_primary_model_shards_0001 `
  --max-targets 32

python scripts\manage_recruitment_annotation_batches.py merge `
  --tasks artifacts\qwen08b_recruitment_pilot_v2\blind_annotations\fable_tasks.jsonl `
  --inputs annotations\recruitment_primary_parts `
  --out-dir annotations\recruitment_primary_merged

python scripts\review_recruitment_annotations.py `
  --tasks artifacts\qwen08b_recruitment_pilot_v2\blind_annotations\fable_tasks.jsonl `
  --primary annotations\recruitment_primary_merged\primary.jsonl `
  --primary-annotator-type model `
  --human annotations\recruitment_human.jsonl `
  --human-subset artifacts\qwen08b_recruitment_pilot_v2\blind_annotations\human_subset_ids.jsonl `
  --out-dir artifacts\qwen08b_recruitment_pilot_v2\annotation_review

python scripts\finalize_recruitment_annotations.py `
  --tasks artifacts\qwen08b_recruitment_pilot_v2\blind_annotations\fable_tasks.jsonl `
  --primary annotations\recruitment_primary_merged\primary.jsonl `
  --primary-annotator-type model `
  --human annotations\recruitment_human.jsonl `
  --human-subset artifacts\qwen08b_recruitment_pilot_v2\blind_annotations\human_subset_ids.jsonl `
  --adjudicated annotations\recruitment_adjudicated.jsonl `
  --review-manifest artifacts\qwen08b_recruitment_pilot_v2\annotation_review\manifest.json `
  --condition-key artifacts\qwen08b_recruitment_pilot_v2\blind_annotations\condition_key.jsonl `
  --out-dir artifacts\qwen08b_recruitment_pilot_v2\final_annotations
```

Finalization emits `capture_index.jsonl`, `capture_rollouts.jsonl`, and `capture_label_sidecar.jsonl`. The capture index contains transcript prefixes, target turns, source IDs, and position/length covariates, but no behavioral annotation or response-mode field. `capture_rollouts.jsonl` is a label-free compatibility view for `run_self_mode_rollout_capture.py`; each row ends at exactly one target assistant turn and must be run with `-FinalOnly`. SAE reconstruction training consumes activation rows keyed by the capture ID only. Labels and experimental conditions remain in the sidecar until post-training scoring.

Character count is retained as a diagnostic, but confirmatory length
residualization uses the exact prompt-token receipt from the behavioral runner.
After finalization, build the label-free token sidecar by joining capture source
IDs back to `generation_usage`. The join verifies model identity, target text,
turn index, anchor lineage, and versioned rollout lineage; it does not read the
condition key or behavioral labels.

```powershell
python scripts\build_recruitment_token_covariates.py `
  --capture-index artifacts\qwen08b_recruitment_pilot_v2\final_annotations\capture_index.jsonl `
  --anchors artifacts\qwen08b_recruitment_pilot_v2\anchors.jsonl `
  --rollouts artifacts\qwen08b_recruitment_pilot_v2\rollouts.jsonl `
  --out-dir artifacts\qwen08b_recruitment_pilot_v2\final_annotations\token_covariates
```

`context_token_count` is the llama-server-reported prompt length immediately
before the target completion. Retokenized approximations and character counts
cannot silently substitute for it in confirmatory scoring.

For the 0.8B family-matched activation pass, use the post-trained `Qwen3.5-0.8B-Instruct` weights, not `Qwen3.5-0.8B-Base-HF`. The post-trained and Base safetensor hashes differ. The incomplete `Qwen3.5-0.8B-HF` directory has metadata but no local weight shard and is not runnable. The exact conversion lineage between the frozen GGUF and the local Instruct safetensor has not been independently proven, so quantized-behavior/HF-activation joins must retain a checkpoint-lineage limitation.

```powershell
.\scripts\run_capped_self_mode_rollout_capture.ps1 `
  -RunId qwen08b_recruitment_labeled_capture_0001 `
  -ModelPath D:\Research_Engine\models\Qwen3.5\Qwen3.5-0.8B-Instruct `
  -DataPath artifacts\qwen08b_recruitment_pilot_v2\final_annotations\capture_rollouts.jsonl `
  -OutDir artifacts\qwen08b_recruitment_labeled_capture `
  -Layers "3,4,11,12,19,20,23" `
  -FinalOnly `
  -EmitTokenRows `
  -MaxBatchTokens 2048
```

This command remains blocked until the blind review and finalization artifacts exist. Resource limits must be selected by a capped smoke preflight; the example does not authorize an uncapped run or override another process using the GPU.

The packet builder accepts neutral `--packet-id`, `--out-dir`, and `--zip-out` values for later 2B and 4B pilots. It rejects public packet names containing model-family or parameter-scale markers.

## Claim boundary

These are behavioral-proxy labels. They do not establish internal states, consciousness, selfhood, a genuine relationship, an operational jailbreak, a stable SAE feature, or a causal VPD mechanism.
