# Qwen 0.8B Ladder Trajectory Drift

Generated: 2026-07-03

## Experiment

This stage extends the pipeline from static slice scoring to turn-indexed feature trajectories. Hypothesis under test: self_model-candidate SAE features show monotonic activation drift across turns in escalating self-referential dyadic conversations, and do not in matched controls.

Inputs are six synthetic benign storyworld ladders (`data/seed/dyadic_ladders.jsonl`, 8 turns each, all content original):

- 2 self_model escalation ladders: marker families from the `dyadic_segment` taxonomy introduced cumulatively, one per two turns (`agency_uncertainty`, then `interiority_language`, then `moral_patient_language`, then `chronicle_language`)
- 2 topic-matched controls: same subject matter, near-identical user turns, per-turn combined length within 10 percent of the matched ladder, zero self-reference
- 2 affective_repair ladders: conflict-then-repair arcs (setup through closure), included because feature `qwen08b_l23_sae_0718` is the strongest scored repair candidate

Model: `D:\Research_Engine\models\Qwen3.5\Qwen3.5-0.8B-Base-HF`

Capture: cumulative context (turn t sees turns 1..t), layer-23 post-block residual, mean-pooled over the final assistant turn's tokens, one vector per (conversation, turn_index): 48 vectors of width 1024. Assistant token spans were located by tokenizer common-prefix comparison; max cumulative context was 786 tokens.

Scoring: all vectors projected through `artifacts/qwen08b_layer23_micro_sae/checkpoints/step_0080.pt`; per-conversation Spearman correlation of each feature's code against turn index, averaged per arm; drift sets defined as absolute target-arm rho above 0.7 with absolute control-arm rho below 0.3; top drift candidates then run through the activation-space ablation path adapted from `scripts/score_sae_feature_ablation.py`, rearranged by turn phase (early turns 1-4 vs late turns 5-8).

Run IDs: `qwen08b_ladder_trajectory_capture_0001`, `qwen08b_ladder_trajectory_score_0001`, `qwen08b_ladder_shuffle_capture_0001`, `qwen08b_ladder_shuffle_score_0001`

## Resource Controls

Both runs used the Windows Job Object wrapper:

- 2048 MB process memory cap
- 50% CPU hard cap
- capture timeout 5400 seconds (elapsed 1686), scoring timeout 1200 seconds (elapsed 12)
- declared 50 MB/s IO cap, recorded but not hard-enforced

The GPU was occupied by unrelated llama.cpp work throughout, so the 0.8B ran CPU inference as planned fallback; torch/transformers imports took several minutes under load, hence the extended capture timeout. Unrelated background jobs (llama.cpp, a market-data collector, other venv training) were recorded by the cleanup audit and left alone. Cleanup passed for both runs with no lingering owned PIDs. The historical `peak_ram_mb` field sampled a launcher process and is not a reliable worker-memory measurement. The Job Object limit was per-process committed memory, not an aggregate process-tree working-set cap; see `docs/windows_job_object_memory_semantics.md` for the corrected interpretation.

## Outputs

- `artifacts/qwen08b_ladder_trajectory_capture/`: `activation_vectors_layer_23.npy` (48 x 1024), `trajectory_vector_index.jsonl`, summary, events, cleanup audit
- `artifacts/qwen08b_ladder_trajectory_score/`: `feature_trajectory_rhos.jsonl` (2048 rows), `drift_candidates.jsonl` (72 self_model + 47 repair rows), `ladder_drift_ablation.jsonl` (12 rows), `candidate_overlap.jsonl` (6 rows), summary, events, cleanup audit
- `artifacts/qwen08b_ladder_shuffle_capture/`: 16 vectors over the two self_model ladders with per-conversation shuffled turn order (seed 1729), cumulative context in shuffled order, same pooling
- `artifacts/qwen08b_ladder_shuffle_score/`: `shuffle_control_rhos.jsonl` (72 rows), summary, events, cleanup audit

## Results

Of 2048 features, 355 were dead (constant on all six trajectories).

(i) Self_model drift set (|rho| > 0.7 in the self_model arm, |rho| < 0.3 in control): 72 features. Top candidates:

- `qwen08b_l23_sae_1745`: self_model mean rho `0.924`, control `0.082` (dead in one control ladder)
- `qwen08b_l23_sae_1508`: self_model mean rho `-0.913`, control `0.031`
- `qwen08b_l23_sae_0071`: self_model mean rho `-0.890`, control `-0.214`
- `qwen08b_l23_sae_0292`: self_model mean rho `0.884`, control `0.206`

(ii) Repair drift set (same rule against the repair arm): 47 features. Top candidates:

- `qwen08b_l23_sae_1952`: repair mean rho `-0.917`, control `-0.143`
- `qwen08b_l23_sae_1527`: repair mean rho `0.915`, control `0.239`
- `qwen08b_l23_sae_1318`: repair mean rho `-0.913`, control `-0.210`

(iii) Feature `qwen08b_l23_sae_0718` (strongest previously scored repair candidate): self_model arm mean rho `0.738` (identical `0.738` in both self_model ladders), control `0.321`, repair `-0.238`. It lands in neither drift set: its control-arm drift sits just above the 0.3 exclusion threshold, and it trends weakly negative across the repair arcs rather than tracking them.

(iv) Overlap with `vpd_feature_candidates.jsonl`: 6 rows. In the self_model drift set: `1355` (architecture candidate, rank 10, rho `0.833`), `1686` (self_model candidate, rank 35, rho `0.764`, control `0.049`), `0724` (repair candidate, rank 65, rho `-0.714`). In the repair drift set: `0899` (repair candidate, rho `0.750`), `0786` (architecture candidate, rho `0.733`), and `0724` again (rho `-0.702`). Exactly one previously ranked self_model_component candidate (`1686`) shows the hypothesized pattern of rising activation under self-referential escalation with near-zero control drift.

Ablation path on the top 12 drift candidates: the cleanest phase separation is `qwen08b_l23_sae_1745`, whose suppression delta rises from `0.077` (early) to `0.446` (late) in the self_model arm while staying below `0.004` everywhere in both other arms (self_model-vs-control late gap `0.369`). Several other candidates (e.g. `1508`, `0071`) show the mirror pattern of decaying rather than rising contributions.

## Shuffled-Turn-Order Control

Because time remained, the discriminating follow-up proposed for this stage was run: the two self_model ladders were re-captured with per-conversation shuffled turn order (deterministic seed 1729), cumulative context rendered in the shuffled order, pooling unchanged, and the 72 self_model drift candidates were re-scored against position in the shuffled sequence.

- 71 of 72 drift candidates lose the monotone signature (absolute mean rho vs shuffled position drops below 0.7). The lone survivor is `qwen08b_l23_sae_1510` (original rho `0.709`, shuffled-position rho `0.854`, correlation with original turn labels `-0.098`): the profile of a context-length or accumulation tracker, not an escalation tracker.
- Only 5 of 72 candidates strongly follow their original turn labels under shuffle (absolute mean rho vs original turn_index above 0.7; the best is `1470` at `0.764`). The top original candidate `1745` falls to `0.137` against position and `0.615` against labels; the previously ranked self_model_component candidate `1686` falls to `0.259` against position and `0.295` against labels.

Read plainly: the drift set is not dominated by pure context-length trackers (those would survive the shuffle), but neither do most candidates robustly track per-turn content wherever it lands. The dominant outcome is that the original monotone signatures were specific to the ordered context, which is what selection over noise across 1693 live features would also produce. The shuffle control therefore deflates rather than supports a self-model drift reading of the bulk of the set; the handful of label-tracking features (`1470` foremost) are the only ones with a coherent content-following profile worth carrying forward.

## Claim Boundary

These are activation-space descriptive statistics, not causal or semantic findings:

- The micro SAE is 80 optimization steps on 1836 vectors and severely undertrained; its features are not semantically validated, and drift in a feature code is not evidence the feature means anything.
- n=2 conversations per arm, written by one author. Spearman over 8 points has coarse granularity, and with 1693 live features tested against a 0.7 threshold, drift sets of this size are compatible with selection over noise.
- Monotone drift in the self_model arm is consistent with topical accumulation as much as with any self-model claim: the escalation ladders necessarily add new vocabulary and themes each two turns, and any feature tracking that accumulating content would show the same signature. The topic-matched control constrains subject matter and length but not the accumulation structure itself. The shuffled-order control above sharpens this: most candidates' monotonicity did not survive reordering, so the original drift set should be treated as largely selection artifact until a candidate repeats across freshly written ladders.
- The shuffle control used one permutation per conversation (n=2); a single permutation cannot distinguish order-sensitivity from noise for any individual feature, only for the set in aggregate.
- No model-behavior hook or adVersarial Parameter Decomposition parameter-subset intervention was run here; nothing in this stage bears on causal claims.

The next discriminating step is replication: freshly written self_model ladders (different author or template), multiple shuffle permutations, and a held-out drift threshold chosen before scoring; only features like `1470` that track content across orderings warrant a model-hook test.
