from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from furling_verifiers.sae_trajectory import score_labeled_sae_trajectory  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Score label-aware SAE training trajectories across saved checkpoints.")
    parser.add_argument("--run-id", default="qwen08b_labeled_sae_training_trajectory_0001")
    parser.add_argument("--checkpoint-dir", type=Path, default=ROOT / "artifacts" / "qwen08b_layer23_micro_sae" / "checkpoints")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "artifacts" / "qwen08b_labeled_sae_training_trajectory")
    parser.add_argument("--context-vectors", type=Path, default=ROOT / "artifacts" / "qwen08b_activation_vector_capture" / "activation_vectors_layer_23.npy")
    parser.add_argument("--context-index", type=Path, default=ROOT / "artifacts" / "qwen08b_activation_vector_capture" / "activation_vector_index.jsonl")
    parser.add_argument("--context-labels", type=Path, default=ROOT / "data" / "seed" / "context_slices.jsonl")
    parser.add_argument("--mode-vectors", type=Path, default=ROOT / "artifacts" / "qwen08b_mode_capture" / "activation_vectors_layer_23.npy")
    parser.add_argument("--mode-index", type=Path, default=ROOT / "artifacts" / "qwen08b_mode_capture" / "mode_vector_index.jsonl")
    parser.add_argument("--ladder-vectors", type=Path, default=ROOT / "artifacts" / "qwen08b_ladder_trajectory_capture" / "activation_vectors_layer_23.npy")
    parser.add_argument("--ladder-index", type=Path, default=ROOT / "artifacts" / "qwen08b_ladder_trajectory_capture" / "trajectory_vector_index.jsonl")
    parser.add_argument("--chunk-size", type=int, default=256)
    parser.add_argument("--top-k-per-label", type=int, default=16)
    parser.add_argument("--min-positive", type=int, default=2)
    parser.add_argument("--min-negative", type=int, default=2)
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(score_labeled_sae_trajectory(parse_args()))
