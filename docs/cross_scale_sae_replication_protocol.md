# Cross-Scale SAE Replication Protocol

## Purpose

This protocol compares controlled SAE findings across Qwen3.5-0.8B, 2B, and
4B without pretending that decoder vectors from different hidden widths occupy
the same feature space. It measures functional replication of a behavioral or
context axis, not latent identity.

## Inputs

Each model supplies `family_axis_scores.jsonl` from the frozen recruitment SAE
scorer. A row is eligible only when it is already a `vpd_audit_candidate`, has
permutation q at most `0.10`, passes terminal and trajectory controls, and keeps
the discovery effect direction on validation and confirmation families.

The three models must have distinct IDs, scale ranks `0,1,2`, and distinct hidden
widths. No raw activations, decoder coordinates, prompt text, or labels are pooled
across models.

## Functional Match

An adjacent-scale edge requires:

- the same preregistered axis;
- the same signed effect direction;
- the same hybrid-block mixer type;
- normalized layer depth difference at most `0.10`;
- one-to-one greedy assignment, prioritized by depth proximity and then the
  weaker held-out replication strength.

The actual sampled Qwen layer schedules differ by substantially less than `0.10`
at corresponding early, middle, late, and terminal mixer-paired sites. A full
ladder result requires a connected family chain from 0.8B through one 2B family
to one 4B family. Family IDs remain model-specific.

## Null

The primary null shuffles axis labels among eligible target-model families while
retaining effect direction, mixer type, normalized depth, family count, and
promotion status. Adjacent-pair match counts and connected full-ladder chain
counts use 2,000 permutations. Their three p-values receive Benjamini-Hochberg
correction.

```powershell
python scripts\score_cross_scale_sae_replication.py `
  --manifest PATH_TO_COMPLETED_THREE_MODEL_MANIFEST `
  --out-dir artifacts\cross_scale_sae_replication
```

## Interpretation

Permitted claim:

> Independently trained stable SAE families show controlled same-direction
> enrichment for the same axis at comparable mixer type and normalized depth
> across the three Qwen scales.

Prohibited claim:

> The three decoder features are the same latent or represent a shared internal
> entity.

Cross-scale functional replication remains correlational. Causal language still
requires model-specific held-out rank-k VPD interventions with equal-norm,
random-direction, and shuffled-label controls.

## Claim Boundary

This method does not establish cross-width feature identity, consciousness,
selfhood, a genuine relationship, an operational jailbreak, or a causal VPD
mechanism.
