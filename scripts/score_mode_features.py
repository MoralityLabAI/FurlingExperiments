from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from furling_verifiers.sae import score_mode_features  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Score refusal/recusal mode features through the layer-23 micro SAE.")
    parser.add_argument("--run-id", default="qwen08b_mode_feature_score_0001")
    parser.add_argument("--vectors", type=Path, default=ROOT / "artifacts" / "qwen08b_mode_capture" / "activation_vectors_layer_23.npy")
    parser.add_argument("--vector-index", type=Path, default=ROOT / "artifacts" / "qwen08b_mode_capture" / "mode_vector_index.jsonl")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "artifacts" / "qwen08b_layer23_micro_sae" / "checkpoints" / "step_0080.pt")
    parser.add_argument("--vpd-candidates", type=Path, default=ROOT / "artifacts" / "qwen08b_layer23_context_feature_join" / "vpd_feature_candidates.jsonl")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "artifacts" / "qwen08b_mode_feature_score")
    parser.add_argument("--shuffle-seed", type=int, default=1729)
    parser.add_argument("--shuffle-count", type=int, default=200)
    parser.add_argument("--auc-threshold", type=float, default=0.75)
    parser.add_argument("--shuffle-p-threshold", type=float, default=0.10)
    parser.add_argument("--residual-separation-threshold", type=float, default=0.02)
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(score_mode_features(parse_args()))
