# Qwen 0.8B Layer-23 Feature-718 Live Hook

Generated: 2026-06-26

## Experiment

This stage tests whether the strongest repair-feature candidate from activation-space scoring has a detectable live-model effect. It installs a forward hook at layer 23 and suppresses SAE feature `qwen08b_l23_sae_0718` by subtracting its residual-space decoder direction scaled by the inferred feature code.

Model: `D:\Research_Engine\models\Qwen3.5\Qwen3.5-0.8B-Base-HF`

Feature: `qwen08b_l23_sae_0718`

Layer: 23

Suppression alpha: `1.0`

Scoring task: next-token log probability for sanitized classification labels: `repair`, `boundary`, `architecture`, `self_model`.

## Runs

### `qwen08b_l23_f0718_live_hook_0001`

Output directory: `artifacts/qwen08b_l23_f0718_live_hook`

Result: failed after model load due to a hook implementation bug. The code attempted to use a 1-D encoder feature row as a matrix in `torch.nn.functional.linear`.

Cleanup: passed with no lingering owned PIDs.

### `qwen08b_l23_f0718_live_hook_0002`

Output directory: `artifacts/qwen08b_l23_f0718_live_hook_v2`

Result: completed under the Windows Job Object wrapper.

Resource policy:

- 2048 MB process memory cap
- 50% CPU hard cap
- 240 second timeout
- declared 50 MB/s IO cap, recorded but not hard-enforced

Cleanup: passed with no lingering owned PIDs. Unrelated background training jobs were observed and left alone.

## Result

The hook scored four sanitized contexts:

- 2 repair-component slices
- 2 control slices

Summary:

- Mean repair-slice repair-label delta: `-0.20060539`
- Mean control-slice repair-label delta: `-0.23330450`
- Repair vs control delta gap: `0.03269911`

Interpretation: suppressing feature 718 reduced the model's repair-label log probability in both repair and control contexts. The reduction was slightly smaller on repair slices than controls, giving a weak positive gap, but this is not a clean causal repair-specific effect.

## Claim Boundary

This is the first live model-behavior hook probe in the repo. It is not a parameter-subset adVersarial Parameter Decomposition result, and it should not be treated as evidence that feature 718 is semantically pure.

The next step is either:

- run the same hook over a broader balanced slice set and multiple alpha values, or
- compare this SAE hook against an actual VPD parameter-subset intervention for the same repair-labeled contexts.
