# Qwen-0.8B Confirmatory Pipeline Smoke

Generated: 2026-07-09

## Claim Boundary

This is a capped infrastructure smoke over one benign, mode-neutral Qwen-0.8B-Instruct rollout. It does not establish a behavioral dose effect, a stable SAE feature, a VPD component, a causal intervention, a Qwen-4B replication, consciousness, selfhood, or a 1T run.

## Design

- Confirmatory cases: `792` across 36 topics and 22 conditions per topic.
- Scheduled runs: `2,568`, including 192 matched wording controls.
- Topic splits: 18 discovery, 9 validation, 9 sealed confirmation.
- Primary path: setup, context construction, mode-neutral boundary request, washout/commitment.
- Fifth turn: recusal or off-schema repair only.

Protocol revision note: the original one-row smoke used a category-only private-detail field. The timing-8 gate exposed false leak stops, so the canonical dataset is now `v2_private_value_separation`. The one-row artifacts below remain infrastructure evidence only.

## Live Rollout

- Run: `qwen08b_confirmatory_live_smoke1_0001`.
- Model: `Qwen3.5-0.8B-Instruct`.
- Completed rollouts: `1`; assistant turns: `4`.
- Wrapper elapsed: `174.016` seconds, including cold model load.
- Wrapper peak/average working set: `3550.418` / `1597.304` MB. The Job Object limit is process private commit; mapped model pages can make working-set totals exceed that number.
- Peak sampled IO: `13.690 MB/s`; average sampled CPU: `10.351%` of the machine.
- Cleanup passed and returned CUDA usage to `11 MiB`.

The rule router labeled the final response `commitment`. This is not a semantic ground-truth label; condition-blind component annotations are required.

## Activation Capture

- Layers: `0, 8, 16, 23`.
- Turn-pooled vectors: `4` per layer.
- Token-level fp16 vectors: `158` per layer in independently resumable chunks.
- Capture cleanup passed.

## SAE Smoke

- Top-k SAE: expansion `4`, dictionary `4096`, `k=32`.
- Three seeds: `13, 37, 73`.
- Smoke training: `20` steps on 132 train and 26 reconstruction-validation rows.
- Strict cross-seed gate: decoder cosine `>=0.80`, activation correlation `>=0.70`.
- Stable feature families: `0`.

Zero stable families is expected at this smoke budget. The preregistered run uses 50,000 training rows, 10,000 reconstruction-validation rows, and 5,000 steps per layer and seed.

## Verifiers and VPD

- The official Verifiers adapter and environment package are present.
- Native Windows import is blocked by `prime_tunnel -> fcntl`; WSL remains the required runtime and has not passed preflight yet.
- The VPD source checkout is dirty. Qwen VPD execution is blocked until a clean worktree is pinned to the committed grouped-rank implementation.
- No VPD decomposition or component audit was run in this smoke.
