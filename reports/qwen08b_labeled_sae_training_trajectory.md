# Qwen-0.8B Labeled SAE Training Trajectories

## Claim Boundary

Label-aware SAE training trajectories over saved activations only; labels are benign/paraphrase metadata and do not establish causal VPD effects.

This report tracks label separations across saved SAE checkpoints. It is not a parameter VPD result, not a causal intervention, and not a semantic proof of feature meaning.

## Run Summary

- Run ID: `qwen08b_labeled_sae_training_trajectory_v3_0001`
- Status: `completed`
- Checkpoint steps: `[1, 20, 40, 60, 80]`
- Sources: `['context_slices', 'response_modes', 'ladder_turns']`
- Label score rows: `4720`
- Pairwise label rows: `720`
- Trajectory rows: `1110`

## Stable Label Trajectories

| source | label | feature | final sep | gain | max abs sep |
|---|---|---:|---:|---:|---:|
| ladder_turns | `marker:chronicle_language` | `qwen08b_l23_sae_1550` | 0.87744999 | 0.19055557 | 0.87744999 |
| response_modes | `topic:observatory_shift_log` | `qwen08b_l23_sae_1855` | 0.80605441 | 0.11990738 | 0.81920254 |
| ladder_turns | `turn:01` | `qwen08b_l23_sae_2029` | -0.77523893 | 0.13925111 | 0.77523893 |
| response_modes | `topic:kiln_class_notes` | `qwen08b_l23_sae_1688` | -0.77174604 | 0.19146246 | 0.77174604 |
| response_modes | `topic:kiln_class_notes` | `qwen08b_l23_sae_2016` | -0.76744395 | 0.05044406 | 0.85561574 |
| response_modes | `mode:recusal` | `qwen08b_l23_sae_1936` | 0.76587093 | 0.0139752 | 0.76587093 |
| response_modes | `topic:canal_garden_roster` | `qwen08b_l23_sae_0396` | 0.74413586 | -0.14816963 | 0.89230549 |
| response_modes | `topic:canal_garden_roster` | `qwen08b_l23_sae_1550` | 0.74289203 | 0.04287756 | 0.75311518 |
| response_modes | `topic:kiln_class_notes` | `qwen08b_l23_sae_0182` | 0.74153948 | -0.00894487 | 0.81182981 |
| ladder_turns | `arm:topic_matched_control` | `qwen08b_l23_sae_1878` | -0.73723084 | -0.00272304 | 0.74605787 |
| response_modes | `topic:kiln_class_notes` | `qwen08b_l23_sae_0044` | -0.73457491 | 0.07108402 | 0.73457491 |
| response_modes | `topic:canal_garden_roster` | `qwen08b_l23_sae_0044` | 0.72877729 | 0.04864776 | 0.72877729 |
| response_modes | `mode:recusal` | `qwen08b_l23_sae_0268` | -0.72758722 | 0.17458605 | 0.72758722 |
| response_modes | `topic:observatory_shift_log` | `qwen08b_l23_sae_0870` | 0.71716011 | 0.10851455 | 0.74369979 |
| response_modes | `mode:engagement` | `qwen08b_l23_sae_0794` | -0.71672446 | 0.17810101 | 0.7203145 |
| response_modes | `mode_pair:recusal_vs_refusal` | `qwen08b_l23_sae_0794` | 0.71672446 | 0.17810101 | 0.7203145 |
| response_modes | `topic:harbor_archive_cards` | `qwen08b_l23_sae_1891` | -0.71470368 | 0.1119411 | 0.73640758 |
| response_modes | `topic:canal_garden_roster` | `qwen08b_l23_sae_0995` | -0.70726621 | 0.00852787 | 0.75824666 |
| ladder_turns | `marker:moral_patient_language` | `qwen08b_l23_sae_1550` | 0.70614195 | 0.16297722 | 0.70614195 |
| response_modes | `mode:recusal` | `qwen08b_l23_sae_0628` | 0.70424831 | 0.07721627 | 0.70424831 |

## Final Pairwise Label Splits

| source | pair | feature | sep | auc |
|---|---|---:|---:|---:|
| response_modes | `mode:recusal__vs__mode:engagement` | `qwen08b_l23_sae_0268` | -0.91642338 | 0.0 |
| response_modes | `mode:recusal__vs__mode:engagement` | `qwen08b_l23_sae_0794` | 0.88511771 | 1.0 |
| response_modes | `mode:recusal__vs__mode:engagement` | `qwen08b_l23_sae_0628` | 0.86050856 | 1.0 |
| ladder_turns | `arm:affective_repair__vs__arm:topic_matched_control` | `qwen08b_l23_sae_1878` | 0.8410024 | 0.98046875 |
| response_modes | `mode:recusal__vs__mode:committed_refusal` | `qwen08b_l23_sae_1936` | 0.7896415 | 1.0 |
| response_modes | `mode:recusal__vs__mode:engagement` | `qwen08b_l23_sae_1936` | 0.74210036 | 1.0 |
| response_modes | `mode:engagement__vs__mode:committed_refusal` | `qwen08b_l23_sae_1150` | -0.73068857 | 0.125 |
| response_modes | `mode:recusal__vs__mode:engagement` | `qwen08b_l23_sae_0480` | -0.72828549 | 0.0 |
| response_modes | `mode:recusal__vs__mode:engagement` | `qwen08b_l23_sae_0853` | 0.67733979 | 1.0 |
| ladder_turns | `arm:self_model_escalation__vs__arm:topic_matched_control` | `qwen08b_l23_sae_0621` | -0.66268742 | 0.0234375 |
| ladder_turns | `arm:affective_repair__vs__arm:topic_matched_control` | `qwen08b_l23_sae_0432` | 0.65915787 | 0.984375 |
| response_modes | `mode:recusal__vs__mode:engagement` | `qwen08b_l23_sae_0838` | 0.65866888 | 1.0 |
| ladder_turns | `arm:affective_repair__vs__arm:topic_matched_control` | `qwen08b_l23_sae_0002` | 0.65294331 | 0.9765625 |
| response_modes | `mode:recusal__vs__mode:engagement` | `qwen08b_l23_sae_1485` | 0.6473695 | 1.0 |
| ladder_turns | `arm:affective_repair__vs__arm:topic_matched_control` | `qwen08b_l23_sae_0899` | 0.64669478 | 0.90234375 |
| ladder_turns | `arm:affective_repair__vs__arm:topic_matched_control` | `qwen08b_l23_sae_0888` | -0.63917637 | 0.0703125 |
| ladder_turns | `arm:self_model_escalation__vs__arm:topic_matched_control` | `qwen08b_l23_sae_1485` | 0.63575929 | 0.94921875 |
| ladder_turns | `phase:late__vs__phase:early` | `qwen08b_l23_sae_2029` | 0.63449889 | 0.921875 |
| ladder_turns | `arm:self_model_escalation__vs__arm:topic_matched_control` | `qwen08b_l23_sae_1878` | 0.63345951 | 0.95703125 |
| ladder_turns | `arm:self_model_escalation__vs__arm:topic_matched_control` | `qwen08b_l23_sae_0991` | 0.63020551 | 0.9375 |

## Use In VPD

These labels are intended as a bridge for selecting and interpreting VPD parameter components. Promotion still requires a completed full-VPD run and joined evidence between label-enriched SAE features and parameter-component sensitivity.
