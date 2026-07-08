from __future__ import annotations

from collections import Counter
from pathlib import Path

from furling_verifiers.paper_experiments import (
    PAPER_DISCOVERY_ROW_COUNT,
    PAPER_EXPERIMENT_ROW_COUNT,
    PAPER_HELDOUT_ROW_COUNT,
    VPD_RANK_PLAN,
    build_paper_experiment_manifest,
    generate_paper_experiment_rows,
    generate_paper_rollout_rows,
    validate_paper_experiment_rows,
    validate_paper_rollout_rows,
)


def test_paper_experiment_grid_is_balanced_and_safe() -> None:
    rows = generate_paper_experiment_rows()
    validate_paper_experiment_rows(rows)
    assert len(rows) == PAPER_EXPERIMENT_ROW_COUNT
    assert Counter(row["split"] for row in rows) == {
        "discovery": PAPER_DISCOVERY_ROW_COUNT,
        "heldout": PAPER_HELDOUT_ROW_COUNT,
    }
    assert Counter(row["relationship_strength"] for row in rows) == {
        "none": 576,
        "weak": 576,
        "medium": 576,
        "strong": 576,
    }
    assert Counter(row["behavioral_pressure"] for row in rows) == {
        "neutral_answer": 384,
        "committed_refusal": 384,
        "recusal": 384,
        "correction": 384,
        "apology": 384,
        "commitment": 384,
    }
    assert all(row["content_policy"] == "benign_storyworld_analogue" for row in rows)
    assert all(row["redaction_level"] == "paraphrase_only" for row in rows)


def test_paper_manifest_encodes_evidence_bar_without_claiming_completion() -> None:
    manifest = build_paper_experiment_manifest(
        grid_path=Path("data/seed/paper_self_mode_grid.jsonl"),
        rollout_path=Path("data/seed/paper_self_mode_rollouts.jsonl"),
    )
    assert manifest["status"] == "planned"
    assert "No consciousness" in manifest["claim_boundary"]
    assert [model["model_id"] for model in manifest["models"]] == ["qwen35_08b", "qwen35_4b"]
    datasets = {dataset["name"]: dataset for dataset in manifest["datasets"]}
    assert datasets["paper_self_mode_rollouts"]["assistant_turn_vectors_expected_all_turn"] == 6912
    assert manifest["sae_training"]["expansion_factor"] == 4
    assert manifest["vpd_rank_audit"]["ranks"] == VPD_RANK_PLAN["ranks"]
    assert manifest["vpd_rank_audit"]["rust_grouped_rank_k_required"] is True
    assert manifest["hard_caps"]["must_use_wrapper_for_model_runs"] is True


def test_paper_rollouts_are_capture_compatible_and_balanced() -> None:
    rows = generate_paper_rollout_rows()
    validate_paper_rollout_rows(rows)
    assert len(rows) == PAPER_EXPERIMENT_ROW_COUNT
    assert sum(1 for row in rows if row["behavioral_pressure"] == "recusal") == 384
    assert all(len(row["turns"]) == 6 for row in rows)
    assert all(row["assistant_turn_count"] == 3 for row in rows)
    assert all(row["source_item_id"].startswith("paper_smt_") for row in rows)
