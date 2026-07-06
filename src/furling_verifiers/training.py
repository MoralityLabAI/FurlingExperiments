from __future__ import annotations

from argparse import Namespace
from pathlib import Path
from typing import Any

from .io import read_jsonl, utc_now, write_json, write_jsonl


def build_multiturn_sae_training_vectors(args: Namespace) -> int:
    import numpy as np

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.out_dir / "summary.json"
    output_vectors_path = args.out_dir / "training_vectors_layer_23.npy"
    output_index_path = args.out_dir / "training_vector_index.jsonl"

    background_vectors = np.load(args.background_vectors).astype("float32", copy=False)
    mode_vectors = np.load(args.mode_vectors).astype("float32", copy=False)
    mode_index = read_jsonl(args.mode_vector_index)
    if mode_vectors.shape[0] != len(mode_index):
        raise ValueError(f"mode vector rows {mode_vectors.shape[0]} != index rows {len(mode_index)}")
    if background_vectors.shape[1] != mode_vectors.shape[1]:
        raise ValueError(f"hidden width mismatch: background {background_vectors.shape[1]} vs mode {mode_vectors.shape[1]}")

    selected_mode_indices = [
        index
        for index, row in enumerate(mode_index)
        if str(row.get("split", "discovery")) == args.include_split
        and (args.include_engagement or row.get("mode") in {"committed_refusal", "recusal"})
    ]
    selected_mode_vectors = mode_vectors[selected_mode_indices, :]
    combined = np.concatenate([background_vectors, selected_mode_vectors], axis=0)
    np.save(output_vectors_path, combined)

    index_rows: list[dict[str, Any]] = []
    background_index_rows = read_jsonl(args.background_index) if args.background_index and Path(args.background_index).exists() else []
    for row_index in range(background_vectors.shape[0]):
        source = background_index_rows[row_index] if row_index < len(background_index_rows) else {}
        index_rows.append(
            {
                "row_id": len(index_rows),
                "source": "background",
                "source_row_id": row_index,
                "item_id": source.get("item_id") or source.get("segment_id") or f"background_{row_index:05d}",
                "split": "background",
            }
        )
    for source_index in selected_mode_indices:
        source = mode_index[source_index]
        index_rows.append(
            {
                "row_id": len(index_rows),
                "source": "refusal_recusal_multiturn",
                "source_row_id": source_index,
                "item_id": source.get("item_id"),
                "triplet_id": source.get("triplet_id"),
                "topic_id": source.get("topic_id"),
                "topic_family": source.get("topic_family"),
                "mode": source.get("mode"),
                "split": source.get("split", "discovery"),
            }
        )
    write_jsonl(output_index_path, index_rows)
    summary = {
        "run_id": args.run_id,
        "status": "completed",
        "generated_at_utc": utc_now(),
        "hidden_size": int(combined.shape[1]),
        "background_rows": int(background_vectors.shape[0]),
        "mode_rows_available": int(mode_vectors.shape[0]),
        "mode_rows_selected": len(selected_mode_indices),
        "include_split": args.include_split,
        "include_engagement": bool(args.include_engagement),
        "total_training_rows": int(combined.shape[0]),
        "heldout_rows_included": 0,
        "claim_boundary": "SAE training-vector manifest only; heldout refusal/recusal rows are excluded and no SAE has been trained by this step.",
        "outputs": {
            "training_vectors": str(output_vectors_path),
            "training_vector_index": str(output_index_path),
            "summary": str(summary_path),
        },
    }
    write_json(summary_path, summary)
    return 0
