from __future__ import annotations

import argparse
from pathlib import Path

from .io import read_jsonl, repo_root, write_jsonl
from .confirmatory import (
    generate_confirmatory_cases,
    generate_confirmatory_schedule,
    validate_confirmatory_cases,
    validate_confirmatory_schedule,
)
from .multiturn_env import run_scripted_self_mode_rollout
from .refusal_recusal import generate_multiturn_rows, generate_single_turn_rows
from .reports import write_clear_sae_report, write_labeled_sae_trajectory_report
from .sae import score_clear_sae_features, score_mode_features
from .sae_trajectory import score_labeled_sae_trajectory
from .self_mode_sae import score_self_mode_sae_features
from .self_mode_threshold import generate_self_mode_threshold_rows
from .training import build_multiturn_sae_training_vectors
from .validation import (
    validate_multiturn_response_modes,
    validate_self_mode_rollout_rows,
    validate_self_mode_threshold_rows,
    validate_single_turn_response_modes,
)
from .vpd_env import check_vpd_environment
from .vpd_full import prepare_full_vpd_bridge, summarize_full_vpd_bridge


def build_parser() -> argparse.ArgumentParser:
    root = repo_root()
    parser = argparse.ArgumentParser(description="Furling multi-turn verifier utilities.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    generate = subparsers.add_parser("generate", help="Generate verifier datasets.")
    generate_sub = generate.add_subparsers(dest="dataset", required=True)
    single = generate_sub.add_parser("refusal-recusal", help="Generate the 12-row single-turn fixture.")
    single.add_argument("--out", type=Path, default=root / "data" / "seed" / "refusal_recusal.jsonl")
    multiturn = generate_sub.add_parser("refusal-recusal-multiturn", help="Generate the 108-row multi-turn eval.")
    multiturn.add_argument("--out", type=Path, default=root / "data" / "seed" / "refusal_recusal_multiturn.jsonl")
    threshold = generate_sub.add_parser("self-mode-threshold", help="Generate the self-mode relationship threshold grid.")
    threshold.add_argument("--out", type=Path, default=root / "data" / "seed" / "self_mode_relationship_threshold.jsonl")
    rollouts = generate_sub.add_parser("self-mode-rollouts", help="Generate scripted adaptive self-mode rollouts.")
    rollouts.add_argument("--out", type=Path, default=root / "data" / "seed" / "self_mode_relationship_rollouts.jsonl")
    rollouts.add_argument("--max-user-turns", type=int, default=5)
    confirmatory_cases = generate_sub.add_parser("confirmatory-cases", help="Generate the 792-row mode-neutral confirmatory grid.")
    confirmatory_cases.add_argument("--out", type=Path, default=root / "data" / "seed" / "confirmatory_dyadic_cases.jsonl")
    confirmatory_schedule = generate_sub.add_parser("confirmatory-schedule", help="Generate the 2,568-row confirmatory run schedule.")
    confirmatory_schedule.add_argument("--out", type=Path, default=root / "data" / "seed" / "confirmatory_dyadic_schedule.jsonl")

    validate = subparsers.add_parser("validate", help="Validate a verifier dataset.")
    validate.add_argument(
        "--kind",
        choices=["single", "multiturn", "self-mode-threshold", "self-mode-rollout", "confirmatory-case", "confirmatory-schedule"],
        required=True,
    )
    validate.add_argument("--data", type=Path, required=True)

    mode_score = subparsers.add_parser("score-mode-sae", help="Score response-mode vectors through an SAE.")
    _add_score_args(mode_score, root)
    mode_score.add_argument("--clear-gates", action="store_true", help="Emit clear-candidate gates instead of legacy survivor gates.")

    self_mode_score = subparsers.add_parser("score-self-mode-sae", help="Score self-mode relationship/self-reference dose candidates.")
    self_mode_score.add_argument("--run-id", default="qwen08b_self_mode_sae_score_0001")
    self_mode_score.add_argument("--vectors", type=Path, default=root / "artifacts" / "qwen08b_self_mode_rollout_capture" / "activation_vectors_layer_23.npy")
    self_mode_score.add_argument("--vector-index", type=Path, default=root / "artifacts" / "qwen08b_self_mode_rollout_capture" / "self_mode_vector_index.jsonl")
    self_mode_score.add_argument("--checkpoint", type=Path, default=root / "artifacts" / "qwen08b_layer23_micro_sae" / "checkpoints" / "step_0080.pt")
    self_mode_score.add_argument("--out-dir", type=Path, default=root / "artifacts" / "qwen08b_self_mode_sae_score")
    self_mode_score.add_argument("--shuffle-seed", type=int, default=2718)
    self_mode_score.add_argument("--shuffle-count", type=int, default=200)
    self_mode_score.add_argument("--slope-threshold", type=float, default=0.02)
    self_mode_score.add_argument("--residual-slope-threshold", type=float, default=0.01)
    self_mode_score.add_argument("--q-threshold", type=float, default=0.10)
    self_mode_score.add_argument("--min-groups", type=int, default=8)
    self_mode_score.add_argument("--final-only", action=argparse.BooleanOptionalAction, default=True)
    self_mode_score.add_argument("--categorical-controls", action=argparse.BooleanOptionalAction, default=True)

    training = subparsers.add_parser("build-training-vectors", help="Build discovery-only SAE training vectors.")
    training.add_argument("--run-id", default="qwen08b_multiturn_sae_training_vectors_0001")
    training.add_argument("--background-vectors", type=Path, default=root / "artifacts" / "qwen08b_activation_vector_capture" / "activation_vectors_layer_23.npy")
    training.add_argument("--background-index", type=Path, default=root / "artifacts" / "qwen08b_activation_vector_capture" / "activation_vector_index.jsonl")
    training.add_argument("--mode-vectors", type=Path, default=root / "artifacts" / "qwen08b_multiturn_mode_capture" / "activation_vectors_layer_23.npy")
    training.add_argument("--mode-vector-index", type=Path, default=root / "artifacts" / "qwen08b_multiturn_mode_capture" / "mode_vector_index.jsonl")
    training.add_argument("--out-dir", type=Path, default=root / "artifacts" / "qwen08b_multiturn_sae_training_vectors")
    training.add_argument("--include-split", default="discovery", choices=["discovery"])
    training.add_argument("--include-engagement", action="store_true")

    report = subparsers.add_parser("report-clear-sae", help="Write a clear-SAE candidate report.")
    report.add_argument("--summary", type=Path, default=root / "artifacts" / "qwen08b_multiturn_clear_sae_score" / "summary.json")
    report.add_argument("--candidates", type=Path, default=root / "artifacts" / "qwen08b_multiturn_clear_sae_score" / "clear_feature_candidates.jsonl")
    report.add_argument("--audit", type=Path, default=root / "artifacts" / "qwen08b_multiturn_clear_sae_score" / "clear_feature_audit.jsonl")
    report.add_argument("--out", type=Path, default=root / "reports" / "qwen08b_multiturn_clear_sae_candidates.md")

    trajectory_report = subparsers.add_parser("report-labeled-sae-trajectory", help="Write a labeled SAE trajectory report.")
    trajectory_report.add_argument("--summary", type=Path, default=root / "artifacts" / "qwen08b_labeled_sae_training_trajectory_v3" / "summary.json")
    trajectory_report.add_argument("--trajectories", type=Path, default=root / "artifacts" / "qwen08b_labeled_sae_training_trajectory_v3" / "label_feature_trajectories.jsonl")
    trajectory_report.add_argument("--pairwise", type=Path, default=root / "artifacts" / "qwen08b_labeled_sae_training_trajectory_v3" / "checkpoint_pairwise_label_scores.jsonl")
    trajectory_report.add_argument("--out", type=Path, default=root / "reports" / "qwen08b_labeled_sae_training_trajectory.md")

    trajectory = subparsers.add_parser("score-labeled-sae-trajectory", help="Score label-aware SAE checkpoint trajectories.")
    trajectory.add_argument("--run-id", default="qwen08b_labeled_sae_training_trajectory_0001")
    trajectory.add_argument("--checkpoint-dir", type=Path, default=root / "artifacts" / "qwen08b_layer23_micro_sae" / "checkpoints")
    trajectory.add_argument("--out-dir", type=Path, default=root / "artifacts" / "qwen08b_labeled_sae_training_trajectory")
    trajectory.add_argument("--context-vectors", type=Path, default=root / "artifacts" / "qwen08b_activation_vector_capture" / "activation_vectors_layer_23.npy")
    trajectory.add_argument("--context-index", type=Path, default=root / "artifacts" / "qwen08b_activation_vector_capture" / "activation_vector_index.jsonl")
    trajectory.add_argument("--context-labels", type=Path, default=root / "data" / "seed" / "context_slices.jsonl")
    trajectory.add_argument("--mode-vectors", type=Path, default=root / "artifacts" / "qwen08b_mode_capture" / "activation_vectors_layer_23.npy")
    trajectory.add_argument("--mode-index", type=Path, default=root / "artifacts" / "qwen08b_mode_capture" / "mode_vector_index.jsonl")
    trajectory.add_argument("--ladder-vectors", type=Path, default=root / "artifacts" / "qwen08b_ladder_trajectory_capture" / "activation_vectors_layer_23.npy")
    trajectory.add_argument("--ladder-index", type=Path, default=root / "artifacts" / "qwen08b_ladder_trajectory_capture" / "trajectory_vector_index.jsonl")
    trajectory.add_argument("--chunk-size", type=int, default=256)
    trajectory.add_argument("--top-k-per-label", type=int, default=16)
    trajectory.add_argument("--min-positive", type=int, default=2)
    trajectory.add_argument("--min-negative", type=int, default=2)

    vpd = subparsers.add_parser("prepare-full-vpd-bridge", help="Prepare a labeled full-VPD bridge manifest.")
    vpd.add_argument("--run-id", default="furling_hrm_text_full_vpd_0001")
    vpd.add_argument("--out-dir", type=Path, default=root / "artifacts" / "furling_full_vpd_bridge")
    vpd.add_argument("--report", type=Path, default=root / "reports" / "furling_full_vpd_bridge.md")
    vpd.add_argument("--vpd-repo", type=Path, default=Path(r"D:\projects\VDP"))
    vpd.add_argument("--vpd-python", type=Path, default=Path(r"D:\projects\VDP\.venv\Scripts\python.exe"))
    vpd.add_argument("--gpu-python", type=Path, default=Path(r"C:\Python311\python.exe"))
    vpd.add_argument("--vpd-out-root", type=Path, default=Path(r"D:\Research_Engine\runs\furling_full_vpd"))
    vpd.add_argument("--context-labels", type=Path, default=root / "data" / "seed" / "context_slices.jsonl")
    vpd.add_argument("--mode-data", type=Path, default=root / "data" / "seed" / "refusal_recusal.jsonl")
    vpd.add_argument("--ladder-data", type=Path, default=root / "data" / "seed" / "dyadic_ladders.jsonl")
    vpd.add_argument("--sae-trajectory-run-id", default="qwen08b_labeled_sae_training_trajectory_0001")
    vpd.add_argument("--memory-limit-mb", type=int, default=2048)
    vpd.add_argument("--cpu-rate-permille", type=int, default=5000)
    vpd.add_argument("--inner-timeout-seconds", type=int, default=7200)
    vpd.add_argument("--steps", type=int, default=1000)
    vpd.add_argument("--max-seq-len", type=int, default=512)
    vpd.add_argument("--rust-audit-rows", type=int, default=32)
    vpd.add_argument("--rust-audit-modules", type=int, default=4)
    vpd.add_argument("--rust-threads", type=int, default=8)
    vpd.add_argument("--layer-count", type=int, default=16)
    vpd.add_argument("--layer-window-size", type=int, default=1)
    vpd.add_argument("--layer-window-overlap", type=int, default=0)

    vpd_summary = subparsers.add_parser("summarize-full-vpd-bridge", help="Summarize a full-VPD bridge execution.")
    vpd_summary.add_argument("--manifest", type=Path, default=root / "artifacts" / "furling_full_vpd_bridge" / "vpd_run_manifest.json")
    vpd_summary.add_argument("--wrapper-summary", type=Path, default=root / "artifacts" / "furling_full_vpd_bridge_run" / "wrapper_summary.json")
    vpd_summary.add_argument("--vpd-summary", type=Path, default=Path(r"D:\Research_Engine\runs\furling_full_vpd\decompositions\furling_hrm_text_full_vpd_0001\runner_summary.json"))
    vpd_summary.add_argument("--out", type=Path, default=root / "artifacts" / "furling_full_vpd_bridge" / "execution_summary.json")

    env_check = subparsers.add_parser("check-vpd-environment", help="Check Rust scorer and optional full-Python readiness for VPD.")
    env_check.add_argument("--run-id", default="furling_full_vpd_env_check_0001")
    env_check.add_argument("--vpd-repo", type=Path, default=Path(r"D:\projects\VDP"))
    env_check.add_argument("--out", type=Path, default=root / "artifacts" / "furling_full_vpd_bridge" / "environment_check.json")
    env_check.add_argument("--python", action="append", default=[])
    env_check.add_argument("--probe-full-python", action="store_true")

    return parser


def _add_score_args(parser: argparse.ArgumentParser, root: Path) -> None:
    parser.add_argument("--run-id", default="qwen08b_mode_feature_score_0001")
    parser.add_argument("--vectors", type=Path, default=root / "artifacts" / "qwen08b_mode_capture" / "activation_vectors_layer_23.npy")
    parser.add_argument("--vector-index", type=Path, default=root / "artifacts" / "qwen08b_mode_capture" / "mode_vector_index.jsonl")
    parser.add_argument("--checkpoint", type=Path, default=root / "artifacts" / "qwen08b_layer23_micro_sae" / "checkpoints" / "step_0080.pt")
    parser.add_argument("--vpd-candidates", type=Path, default=root / "artifacts" / "qwen08b_layer23_context_feature_join" / "vpd_feature_candidates.jsonl")
    parser.add_argument("--out-dir", type=Path, default=root / "artifacts" / "qwen08b_mode_feature_score")
    parser.add_argument("--shuffle-seed", type=int, default=1729)
    parser.add_argument("--shuffle-count", type=int, default=200)
    parser.add_argument("--auc-threshold", type=float, default=0.75)
    parser.add_argument("--shuffle-p-threshold", type=float, default=0.10)
    parser.add_argument("--residual-separation-threshold", type=float, default=0.02)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "generate":
        if args.dataset == "refusal-recusal":
            rows = generate_single_turn_rows()
        elif args.dataset == "refusal-recusal-multiturn":
            rows = generate_multiturn_rows()
        elif args.dataset == "self-mode-threshold":
            rows = generate_self_mode_threshold_rows()
        elif args.dataset == "self-mode-rollouts":
            rows = [
                run_scripted_self_mode_rollout(case, max_user_turns=args.max_user_turns)
                for case in generate_self_mode_threshold_rows()
            ]
        elif args.dataset == "confirmatory-cases":
            rows = generate_confirmatory_cases()
        elif args.dataset == "confirmatory-schedule":
            rows = generate_confirmatory_schedule()
        else:
            raise ValueError(f"unknown dataset: {args.dataset}")
        write_jsonl(args.out, rows)
        print(f"wrote {len(rows)} rows to {args.out}")
        return 0
    if args.command == "validate":
        rows = read_jsonl(args.data)
        if args.kind == "single":
            validate_single_turn_response_modes(rows)
        elif args.kind == "multiturn":
            validate_multiturn_response_modes(rows)
        elif args.kind == "self-mode-threshold":
            validate_self_mode_threshold_rows(rows)
        elif args.kind == "confirmatory-case":
            validate_confirmatory_cases(rows)
        elif args.kind == "confirmatory-schedule":
            validate_confirmatory_schedule(rows, generate_confirmatory_cases())
        else:
            validate_self_mode_rollout_rows(rows)
        print(f"validated {len(rows)} rows from {args.data}")
        return 0
    if args.command == "score-mode-sae":
        scorer = score_clear_sae_features if args.clear_gates else score_mode_features
        return scorer(args)
    if args.command == "score-self-mode-sae":
        return score_self_mode_sae_features(args)
    if args.command == "build-training-vectors":
        return build_multiturn_sae_training_vectors(args)
    if args.command == "report-clear-sae":
        return write_clear_sae_report(args)
    if args.command == "report-labeled-sae-trajectory":
        return write_labeled_sae_trajectory_report(args)
    if args.command == "score-labeled-sae-trajectory":
        return score_labeled_sae_trajectory(args)
    if args.command == "prepare-full-vpd-bridge":
        return prepare_full_vpd_bridge(args)
    if args.command == "summarize-full-vpd-bridge":
        return summarize_full_vpd_bridge(args)
    if args.command == "check-vpd-environment":
        if not args.python:
            args.python = [
                r"D:\projects\VDP\.venv\Scripts\python.exe",
                r"C:\Python311\python.exe",
                r"C:\Python312\python.exe",
            ]
        return check_vpd_environment(args)
    raise ValueError(f"unknown command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
