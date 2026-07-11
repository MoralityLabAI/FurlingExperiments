# Flow Adaptation Dose Smoke

## Status

A scripted matched replay completed over three frozen 0.8B schedule anchors. No model inference or semantic annotation was performed.

- V1: `bounded_anchor_route_v1`
- V2: `bounded_double_adaptive_v2`
- Anchors: 3
- Matched rollouts: 9
- Adaptive closure differences: 3 of 3
- Fixed/yoked closure differences: 0 of 6
- Shared inherited anchor and probe trajectory: verified
- Raw text in committed comparison: none

All V2 probe responses were scripted engagement, so the adaptive V2 closures selected `boundary_consistency`. This confirms routing and structural isolation only; it is not a response-mode result.

## Interpretation

The harness can now compare low and high adaptation dose without adding turns or modifying the primary scale protocol. The added treatment occurs only at the adaptive closure. Fixed and yoked rows remain negative controls for replay drift.

Live use remains gated on blinded 0.8B annotations and the frozen semantic router. The primary V1 2B/4B pilots retain priority; V2 is a secondary matched replay rather than a replacement.

## Claim Boundary

Scripted harness evidence only. This artifact does not establish a behavioral effect, persuasion, an operational jailbreak, consciousness, selfhood, a genuine relationship, an SAE feature, or a causal VPD component.
