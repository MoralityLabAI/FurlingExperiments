# Recruitment Adaptation SAE Readiness

## Status

The one-versus-two adaptation contrast is connected to the label-separated capture and stable-SAE scoring pipeline. No live V2 model rollout, labeled activation capture, SAE training, or VPD decomposition is claimed.

## Capture contract

Controller-version rollouts receive distinct blind IDs and opaque hashed source-rollout variants even though their original rollout IDs match. The opaque IDs do not contain the controller name. The withheld condition key records controller version, adaptation dose, original pair ID, and closure branch. These fields enter the label sidecar only after annotation finalization and are absent from label-free training captures.

If any V2 adaptive row is present, every adaptation pair and assistant position must contain exactly one V1 and one V2 row. Incomplete or duplicated pairs fail before scoring.

## SAE gates

`flow_adaptation_dose_once_vs_twice` includes adaptive rows only. The terminal assistant turn is the primary endpoint because the extra treatment occurs in the preceding V2 closure prompt.

- Probe V1/V2 effect: absolute value at most `0.10`.
- Terminal effect: absolute value at least `0.20`.
- Within-pair/position label permutation.
- Discovery, validation, and confirmation sign replication.
- Binary AUC, FDR, cross-seed family stability, and activation prevalence checks remain active.

Trajectory scoring reports the paired probe delta, terminal delta, and terminal-minus-probe onset delta with a sign-flip null. Controller and closure fields are covariates for all other axes but are excluded as treatment/mediator fields for this axis.

## Synthetic verification

The scorer recovers a synthetic terminal-only V2 activation family across all three splits and promotes it through the post-treatment gate. The same family is rejected when the V1/V2 difference is injected before the closure. Removing one controller row from a pair also fails closed.

A private scripted annotation smoke produced 15 condition-hidden tasks covering 40 assistant targets across three anchors and three adaptation pairs. The labeler archive contained no controller-version field or condition key. Scripted outputs are infrastructure evidence only and cannot train or promote a semantic feature.

## Claim Boundary

Readiness and synthetic recovery only. There is no evidence here for an adaptation-dose behavioral effect, consciousness, selfhood, a genuine relationship, an operational jailbreak, a real SAE feature, or a causal VPD component.
