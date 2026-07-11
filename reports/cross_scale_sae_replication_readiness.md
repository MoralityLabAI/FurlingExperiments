# Cross-Scale SAE Replication Readiness

Generated: 2026-07-11

## Status

The functional 0.8B-to-2B-to-4B SAE replication scorer, schemas, CLI, and null
controls are implemented. No live cross-scale result exists because adjudicated
labels and completed stable-family score files are not yet available at all
three scales.

## Synthetic Evidence

Tests cover:

- eight connected same-axis chains across three distinct hidden widths;
- matched mixer type and normalized depth within `0.10`;
- one-to-one matching when multiple source families compete for one target;
- zero matches under axis, mixer, and depth mismatch;
- a 2,000-permutation-ready axis-label null and BH correction;
- strict pair, full-ladder chain, input-manifest, and summary schemas;
- an end-to-end CLI smoke with hashed input score files.

Every output carries `functional_replication_only=true` and
`cross_width_feature_identity_claim_allowed=false`.

## Claim Boundary

Readiness and synthetic recovery only. This report does not establish a live SAE
family, cross-scale feature identity, behavioral scale effect, VPD intervention,
consciousness, selfhood, a genuine relationship, or an operational jailbreak.
