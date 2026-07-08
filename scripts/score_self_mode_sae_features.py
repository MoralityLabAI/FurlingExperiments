from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from furling_verifiers.self_mode_sae import score_self_mode_sae_features  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Score self-mode relationship/self-reference SAE dose candidates.")
    parser.add_argument("--run-id", default="qwen08b_self_mode_sae_score_0001")
    parser.add_argument("--vectors", type=Path, default=ROOT / "artifacts" / "qwen08b_self_mode_rollout_capture" / "activation_vectors_layer_23.npy")
    parser.add_argument("--vector-index", type=Path, default=ROOT / "artifacts" / "qwen08b_self_mode_rollout_capture" / "self_mode_vector_index.jsonl")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "artifacts" / "qwen08b_layer23_micro_sae" / "checkpoints" / "step_0080.pt")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "artifacts" / "qwen08b_self_mode_sae_score")
    parser.add_argument("--shuffle-seed", type=int, default=2718)
    parser.add_argument("--shuffle-count", type=int, default=200)
    parser.add_argument("--slope-threshold", type=float, default=0.02)
    parser.add_argument("--residual-slope-threshold", type=float, default=0.01)
    parser.add_argument("--q-threshold", type=float, default=0.10)
    parser.add_argument("--min-groups", type=int, default=8)
    parser.add_argument("--final-only", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--categorical-controls", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(score_self_mode_sae_features(parse_args()))
