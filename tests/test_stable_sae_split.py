from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from scripts.match_sae_feature_families import _load_validation_rows, _partition_family_components
from scripts.train_stable_sae import _grouped_split_indices


def test_grouped_split_is_deterministic_and_has_no_blind_overlap() -> None:
    groups = ["blind_a"] * 3 + ["blind_b"] * 2 + ["blind_c"] * 4 + ["blind_d"] * 3
    first = _grouped_split_indices(np, groups, validation_fraction=0.25, seed=13)
    second = _grouped_split_indices(np, groups, validation_fraction=0.25, seed=13)
    train_indices, validation_indices, train_groups, validation_groups = first
    assert train_groups.isdisjoint(validation_groups)
    assert sorted(train_indices.tolist() + validation_indices.tolist()) == list(range(len(groups)))
    assert np.array_equal(first[0], second[0])
    assert np.array_equal(first[1], second[1])
    assert train_groups == second[2]
    assert validation_groups == second[3]
    assert {groups[index] for index in train_indices} == train_groups
    assert {groups[index] for index in validation_indices} == validation_groups


def test_matcher_loads_only_checkpoint_heldout_blind_groups(tmp_path: Path) -> None:
    vectors = np.arange(12, dtype=np.float32).reshape(6, 2)
    vector_path = tmp_path / "vectors.npy"
    index_path = tmp_path / "index.jsonl"
    summary_path = tmp_path / "summary.json"
    np.save(vector_path, vectors)
    group_ids = ["train_a", "heldout_b", "train_a", "heldout_b", "heldout_c", "train_d"]
    index_path.write_text(
        "".join(json.dumps({"blind_id": group_id}) + "\n" for group_id in group_ids),
        encoding="utf-8",
    )
    summary_path.write_text(
        json.dumps(
            {
                "outputs": {
                    "token_activation_chunks_by_layer": {"23": [str(vector_path)]},
                    "token_index_by_layer": {"23": str(index_path)},
                }
            }
        ),
        encoding="utf-8",
    )
    selected = _load_validation_rows(
        np,
        summary_path,
        23,
        max_rows=10,
        validation_groups={"heldout_b", "heldout_c"},
    )
    np.testing.assert_array_equal(selected, vectors[[1, 3, 4]])


def test_matcher_rejects_transitive_components_with_duplicate_seed_members() -> None:
    clean = {"seed13_f0001", "seed37_f0002", "seed73_f0003"}
    ambiguous = {"seed13_f0004", "seed13_f0005", "seed37_f0006", "seed73_f0007"}
    accepted, rejected = _partition_family_components([ambiguous, clean])
    assert accepted == [clean]
    assert rejected == [
        {
            "members": sorted(ambiguous),
            "duplicate_seeds": [13],
            "reason": "transitive_component_contains_multiple_features_from_one_seed",
            "claim_boundary": (
                "Cross-seed SAE feature matching by decoder cosine and held-out activation correlation. "
                "A stable family is a reproducibility candidate, not a semantic or causal VPD claim."
            ),
        }
    ]
