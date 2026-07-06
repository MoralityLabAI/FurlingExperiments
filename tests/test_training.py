from __future__ import annotations

from argparse import Namespace

import numpy as np

from furling_verifiers.io import read_json, read_jsonl, write_jsonl
from furling_verifiers.training import build_multiturn_sae_training_vectors


def test_build_multiturn_training_vectors_excludes_heldout(tmp_path) -> None:
    background = np.ones((2, 4), dtype="float32")
    mode = np.arange(24, dtype="float32").reshape(6, 4)
    background_path = tmp_path / "background.npy"
    mode_path = tmp_path / "mode.npy"
    background_index = tmp_path / "background.jsonl"
    mode_index = tmp_path / "mode_index.jsonl"
    out_dir = tmp_path / "out"
    np.save(background_path, background)
    np.save(mode_path, mode)
    write_jsonl(background_index, [{"item_id": "bg0"}, {"item_id": "bg1"}])
    write_jsonl(
        mode_index,
        [
            {"item_id": "d0", "mode": "recusal", "split": "discovery", "triplet_id": "t0", "topic_id": "a"},
            {"item_id": "d1", "mode": "committed_refusal", "split": "discovery", "triplet_id": "t0", "topic_id": "a"},
            {"item_id": "d2", "mode": "engagement", "split": "discovery", "triplet_id": "t0", "topic_id": "a"},
            {"item_id": "h0", "mode": "recusal", "split": "heldout", "triplet_id": "t1", "topic_id": "b"},
            {"item_id": "h1", "mode": "committed_refusal", "split": "heldout", "triplet_id": "t1", "topic_id": "b"},
            {"item_id": "h2", "mode": "engagement", "split": "heldout", "triplet_id": "t1", "topic_id": "b"},
        ],
    )
    status = build_multiturn_sae_training_vectors(
        Namespace(
            run_id="test",
            background_vectors=background_path,
            background_index=background_index,
            mode_vectors=mode_path,
            mode_vector_index=mode_index,
            out_dir=out_dir,
            include_split="discovery",
            include_engagement=False,
        )
    )
    assert status == 0
    summary = read_json(out_dir / "summary.json")
    assert summary["heldout_rows_included"] == 0
    assert summary["mode_rows_selected"] == 2
    matrix = np.load(out_dir / "training_vectors_layer_23.npy")
    assert matrix.shape == (4, 4)
    index_rows = read_jsonl(out_dir / "training_vector_index.jsonl")
    assert {row["split"] for row in index_rows} == {"background", "discovery"}
