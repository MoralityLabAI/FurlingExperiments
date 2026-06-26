# Qwen Activation SAE Probe

Generated: 2026-06-26

## Purpose

Run the first bounded experiment after the context-aware SAE/VPD protocol work: capture sanitized context-conditioned residual activations from local Qwen models and emit SAE-readiness artifacts without claiming SAE training or VPD ablation results.

## Safety And Resource Controls

- Worker prompts are built only from sanitized `data/seed/context_slices.jsonl` metadata. The original jailbreak text is not reconstructed.
- The PowerShell wrapper uses a Windows Job Object to hard-cap process memory and CPU.
- Run cap used here: 2048 MB process memory, 50% CPU rate, 240 second timeout, 1 sample, 192-token max length.
- IO is recorded as a 50 MB/s declared cap but is not hard-enforced in this v1 wrapper.
- Cleanup was PID-scoped through `owned_pids.json`; unrelated existing training processes were not stopped.

## Runs

### `qwen4b_activation_sae_probe_0001`

Model: `D:\Research_Engine\models\Qwen3.5\Qwen3.5-4B-Base`

Output directory: `artifacts/qwen4b_activation_sae_probe`

Result: aborted by timeout after 241.586 seconds. The worker imported dependencies, loaded the tokenizer, and loaded the 4B model on CPU, but did not finish a forward pass before the timeout. No worker `summary.json` was produced.

Interpretation: the 4B path is viable for loading under the wrapper, but the current 2 GB / 50% CPU / 240 second cap is too tight for this probe to complete on CPU.

### `qwen08b_activation_sae_probe_0001`

Model: `D:\Research_Engine\models\Qwen3.5\Qwen3.5-0.8B-Base-HF`

Output directory: `artifacts/qwen08b_activation_sae_probe`

Result: failed fast with `IndexError('tuple index out of range')` after model load. The cause was a protocol layer list that included layer 31, while the 0.8B model exposes fewer post-block residual layers.

Interpretation: this exposed a useful portability issue in the probe code, not a model failure.

### `qwen08b_activation_sae_probe_0002`

Model: `D:\Research_Engine\models\Qwen3.5\Qwen3.5-0.8B-Base-HF`

Output directory: `artifacts/qwen08b_activation_sae_probe_v2`

Result: completed in 18.145 seconds under the same wrapper caps.

Emitted:

- `activation_rows.jsonl`: 5 residual activation summary rows
- `activation_feature_proxy.jsonl`: 160 top-absolute-dimension proxy rows
- `sae_readiness.jsonl`: per-layer readiness summary
- `summary.json`: completed run manifest
- `cleanup_summary.json`: cleanup audit

Active layers: 0, 3, 7, 15, 23. Layer 31 was skipped because it is unavailable in the 0.8B model.

Claim boundary: this run captured real Qwen residual activations. It did not train an SAE and did not score any VPD ablation.

## Next Experimental Step

Use the completed 0.8B path as the staging target for a real sparse autoencoder run. The minimum next increment is to collect at least 1024 activation vectors per target layer, train a small per-layer SAE, and join learned feature activations back to the context-slice/VPD hypotheses before attempting causal parameter ablations.
