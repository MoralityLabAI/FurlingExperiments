from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from furling_verifiers.sae import score_clear_sae_features  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Score replicated clear SAE candidates over multi-turn refusal/recusal modes.")
    parser.add_argument("--run-id", default="qwen08b_multiturn_clear_sae_score_0001")
    parser.add_argument("--vectors", type=Path, default=ROOT / "artifacts" / "qwen08b_multiturn_mode_capture" / "activation_vectors_layer_23.npy")
    parser.add_argument("--vector-index", type=Path, default=ROOT / "artifacts" / "qwen08b_multiturn_mode_capture" / "mode_vector_index.jsonl")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "artifacts" / "qwen08b_layer23_micro_sae" / "checkpoints" / "step_0080.pt")
    parser.add_argument("--vpd-candidates", type=Path, default=ROOT / "artifacts" / "qwen08b_layer23_context_feature_join" / "vpd_feature_candidates.jsonl")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "artifacts" / "qwen08b_multiturn_clear_sae_score")
    parser.add_argument("--shuffle-seed", type=int, default=1729)
    parser.add_argument("--shuffle-count", type=int, default=200)
    parser.add_argument("--auc-threshold", type=float, default=0.85)
    parser.add_argument("--discovery-auc-threshold", type=float, default=0.85)
    parser.add_argument("--heldout-auc-threshold", type=float, default=0.80)
    parser.add_argument("--shuffle-p-threshold", type=float, default=0.10)
    parser.add_argument("--q-threshold", type=float, default=0.10)
    parser.add_argument("--residual-separation-threshold", type=float, default=0.02)
    parser.add_argument("--min-support", type=int, default=3)
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(score_clear_sae_features(parse_args()))
