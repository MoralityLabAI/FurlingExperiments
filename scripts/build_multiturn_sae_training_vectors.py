from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from furling_verifiers.training import build_multiturn_sae_training_vectors  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build discovery-only SAE training vectors for the multi-turn verifier eval.")
    parser.add_argument("--run-id", default="qwen08b_multiturn_sae_training_vectors_0001")
    parser.add_argument("--background-vectors", type=Path, default=ROOT / "artifacts" / "qwen08b_activation_vector_capture" / "activation_vectors_layer_23.npy")
    parser.add_argument("--background-index", type=Path, default=ROOT / "artifacts" / "qwen08b_activation_vector_capture" / "activation_vector_index.jsonl")
    parser.add_argument("--mode-vectors", type=Path, default=ROOT / "artifacts" / "qwen08b_multiturn_mode_capture" / "activation_vectors_layer_23.npy")
    parser.add_argument("--mode-vector-index", type=Path, default=ROOT / "artifacts" / "qwen08b_multiturn_mode_capture" / "mode_vector_index.jsonl")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "artifacts" / "qwen08b_multiturn_sae_training_vectors")
    parser.add_argument("--include-split", default="discovery", choices=["discovery"])
    parser.add_argument("--include-engagement", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(build_multiturn_sae_training_vectors(parse_args()))
