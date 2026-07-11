from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from furling_verifiers.annotations import file_sha256  # noqa: E402
from furling_verifiers.cross_scale_sae import ScaleModel, score_cross_scale_replication  # noqa: E402
from furling_verifiers.io import read_json, read_jsonl, utc_now, write_json, write_jsonl  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Score functional SAE replication across the 0.8B, 2B, and 4B ladder.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--permutations", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20260711)
    return parser.parse_args()


def _resolve(path_text: str) -> Path:
    path = Path(path_text)
    return path if path.is_absolute() else ROOT / path


def main() -> int:
    args = parse_args()
    manifest = read_json(args.manifest)
    models = manifest.get("models", [])
    if len(models) != 3:
        raise ValueError("cross-scale SAE manifest requires exactly three models")
    model_rows = []
    score_fingerprints = []
    for row in models:
        path = _resolve(str(row["family_axis_scores"]))
        if not path.exists():
            raise FileNotFoundError(f"cross-scale SAE score file is missing: {path}")
        model = ScaleModel(
            model_id=str(row["model_id"]),
            scale_rank=int(row["scale_rank"]),
            n_layers=int(row["n_layers"]),
            hidden_width=int(row["hidden_width"]),
        )
        model_rows.append((model, read_jsonl(path)))
        score_fingerprints.append(
            {"model_id": model.model_id, "path": str(path), "sha256": file_sha256(path)}
        )
    pairs, chains, summary = score_cross_scale_replication(
        model_rows,
        permutations=args.permutations,
        seed=args.seed,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    pair_path = args.out_dir / "functional_pair_matches.jsonl"
    chain_path = args.out_dir / "full_ladder_chains.jsonl"
    summary_path = args.out_dir / "summary.json"
    write_jsonl(pair_path, pairs)
    write_jsonl(chain_path, chains)
    write_json(
        summary_path,
        {
            "run_id": str(manifest["run_id"]),
            "status": "completed",
            "generated_at_utc": utc_now(),
            **summary,
            "input_sha256": {
                "manifest": file_sha256(args.manifest),
                "family_axis_scores": score_fingerprints,
            },
            "outputs": {
                "functional_pair_matches": str(pair_path),
                "full_ladder_chains": str(chain_path),
                "summary": str(summary_path),
            },
        },
    )
    print(
        json.dumps(
            {
                "pair_match_count": len(pairs),
                "full_ladder_chain_count": len(chains),
                "summary": str(summary_path),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
