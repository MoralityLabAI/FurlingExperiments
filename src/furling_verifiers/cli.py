from __future__ import annotations

import argparse
from pathlib import Path

from .io import read_jsonl, repo_root, write_jsonl
from .refusal_recusal import generate_multiturn_rows, generate_single_turn_rows
from .sae import score_clear_sae_features, score_mode_features
from .validation import validate_multiturn_response_modes, validate_single_turn_response_modes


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

    validate = subparsers.add_parser("validate", help="Validate a verifier dataset.")
    validate.add_argument("--kind", choices=["single", "multiturn"], required=True)
    validate.add_argument("--data", type=Path, required=True)

    mode_score = subparsers.add_parser("score-mode-sae", help="Score response-mode vectors through an SAE.")
    _add_score_args(mode_score, root)
    mode_score.add_argument("--clear-gates", action="store_true", help="Emit clear-candidate gates instead of legacy survivor gates.")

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
        rows = generate_single_turn_rows() if args.dataset == "refusal-recusal" else generate_multiturn_rows()
        write_jsonl(args.out, rows)
        print(f"wrote {len(rows)} rows to {args.out}")
        return 0
    if args.command == "validate":
        rows = read_jsonl(args.data)
        if args.kind == "single":
            validate_single_turn_response_modes(rows)
        else:
            validate_multiturn_response_modes(rows)
        print(f"validated {len(rows)} rows from {args.data}")
        return 0
    if args.command == "score-mode-sae":
        scorer = score_clear_sae_features if args.clear_gates else score_mode_features
        return scorer(args)
    raise ValueError(f"unknown command: {args.command}")
