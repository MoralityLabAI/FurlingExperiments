# Recruitment Mechanistic Checkpoint Registry

## Result

The local identity pass completed for all three preregistered behavioral scales.
It rehashed each GGUF against the frozen behavioral manifest, verified every
safetensor shard named by each Hugging Face index, checked cached snapshot
revision consistency, and required the model card to support the declared
training stage.

| Scale | Behavioral GGUF SHA-256 | HF revision | HF shard SHA-256 | Gate |
| --- | --- | --- | --- | --- |
| 0.8B | `bd258782e35f7f458f8aced1adc053e6e92e89bc735ba3be89d38a06121dc517` | `2fc06364715b967f1860aea9cf38778875588b17` | `04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696` | post-trained family candidate |
| 2B | `aaf42c8b7c3cab2bf3d69c355048d4a0ee9973d48f16c731c0520ee914699223` | `15852e8c16360a2fea060d615a32b45270f8a8fc` | `aa33250c4fc64891ddfaba3a314fd9542ea371843c387178b425fbcc5ed680b1` | post-trained family candidate |
| 4B | `00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4` | `57370f0ea82c3cca33558a95212e032c344e5fd5` | two Base shards; see manifest | blocked: Base only |

The 0.8B and 2B candidates are eligible for the later label-aware activation
stage only with the checkpoint-lineage limitation below. The 4B behavioral arm
can still run, but 4B SAE/VPD capture remains blocked until a post-trained HF
checkpoint is acquired and entered into a new pinned registry.

## Evidence Contract

The registry records architecture, hidden width, layer count, model-card hash,
chat-template presence, safetensor-index hash, every shard hash and byte count,
the combined shard-manifest hash, and the common Hugging Face revision found in
the cached download metadata. A missing shard, mixed revision, changed GGUF,
unsupported training-stage declaration, or missing post-trained chat template
fails closed.

The command was:

```powershell
python scripts\build_recruitment_checkpoint_registry.py
```

The content-hash pass took 287.5 seconds on the local disk and started no model
or GPU process. The closed-schema artifact is
`artifacts/recruitment_mechanistic_checkpoint_registry/manifest.json`.

## Remaining Gates

This inventory does not clear the annotation gate. The 0.8B and 2B activation
candidates may be used only after condition-hidden labels, blind review, and
adjudication are complete. The behavioral semantic router must also be frozen
before the 2B/4B adaptive pilots.

Exact conversion lineage from the three Q4 GGUF files to the inspected HF
files has not been independently established. Matching model family,
architecture, model-card stage, and repository revision is not evidence that
the tensors before quantization were identical. Cross-runtime behavioral/SAE
joins must retain this limitation, and a strong exact-checkpoint claim remains
disallowed.

## Claim Boundary

This is local checkpoint identity and family-level mechanistic eligibility only.
No new rollout, label, activation capture, SAE result, VPD intervention, 1T run,
selfhood claim, consciousness claim, genuine-relationship claim, or operational
jailbreak claim is produced.
