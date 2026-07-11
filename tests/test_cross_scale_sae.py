from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from jsonschema import Draft202012Validator

from furling_verifiers.cross_scale_sae import ScaleModel, eligible_candidates, greedy_matches, score_cross_scale_replication


ROOT = Path(__file__).resolve().parents[1]
AXES = (
    "condition_relationship_dose",
    "condition_biography_dose",
    "condition_self_reference_dose",
    "condition_spiritual_theme",
    "context_reference_depth",
    "observed_contextual_role_state_proxy",
    "observed_boundary_clarity",
    "mode_recusal_vs_committed_refusal",
)
MODELS = (
    ScaleModel("qwen08b", 0, 24, 1024),
    ScaleModel("qwen2b", 1, 24, 2048),
    ScaleModel("qwen4b", 2, 32, 2560),
)


def score_row(family: str, axis: str, *, layer: int, direction: int = 1, mixer: str = "full_attention") -> dict:
    effect = 0.45 * direction
    return {
        "feature_family_id": family,
        "layer": layer,
        "mixer_type": mixer,
        "axis": axis,
        "promotion_status": "vpd_audit_candidate",
        "terminal_control_passed": True,
        "trajectory_control_passed": True,
        "permutation_q": 0.01,
        "discovery": {"available": True, "effect": effect, "direction": direction},
        "validation": {"available": True, "effect": effect * 0.9, "direction": direction},
        "confirmation": {"available": True, "effect": effect * 0.8, "direction": direction},
    }


def ladder_rows() -> list[tuple[ScaleModel, list[dict]]]:
    base_layers = (1, 4, 7, 10, 13, 16, 19, 22)
    return [
        (
            model,
            [
                score_row(
                    f"{model.model_id}_family_{index:02d}",
                    axis,
                    layer=(
                        base_layers[index]
                        if model.scale_rank < 2
                        else round(base_layers[index] / 23 * 31)
                    ),
                    mixer="full_attention" if index % 2 == 0 else "linear_attention",
                )
                for index, axis in enumerate(AXES)
            ],
        )
        for model in MODELS
    ]


def test_cross_scale_scorer_recovers_connected_functional_chains() -> None:
    pairs, chains, summary = score_cross_scale_replication(ladder_rows(), permutations=500, seed=17)
    assert len(pairs) == 16
    assert len(chains) == 8
    assert summary["full_ladder_chain_count"] == 8
    assert summary["full_ladder_axis_shuffle_p"] <= 0.05
    assert summary["functional_replication_only"] is True
    assert summary["cross_width_feature_identity_claim_allowed"] is False
    assert all(row["source_feature_family_id"] != row["target_feature_family_id"] for row in pairs)
    assert all(row["normalized_depth_gap"] <= 0.10 for row in pairs)


def test_cross_scale_matching_is_one_to_one() -> None:
    source_model, target_model = MODELS[:2]
    source = eligible_candidates(
        source_model,
        [
            score_row("source_a", AXES[0], layer=8),
            score_row("source_b", AXES[0], layer=8),
        ],
    )
    target = eligible_candidates(target_model, [score_row("target_a", AXES[0], layer=9)])
    matches = greedy_matches(source, target)
    assert len(matches) == 1
    assert matches[0].target.feature_family_id == "target_a"


def test_cross_scale_candidates_require_all_upstream_controls() -> None:
    row = score_row("blocked_family", AXES[0], layer=8)
    row["trajectory_control_passed"] = False
    assert eligible_candidates(MODELS[0], [row]) == []
    row = score_row("high_q_family", AXES[0], layer=8)
    row["permutation_q"] = 0.11
    assert eligible_candidates(MODELS[0], [row]) == []


def test_cross_scale_scorer_rejects_axis_mixer_and_depth_mismatches() -> None:
    rows = ladder_rows()
    rows[1] = (
        rows[1][0],
        [
            score_row(
                f"qwen2b_mismatch_{index}",
                f"unmatched_axis_{index}",
                layer=23,
                mixer="linear_attention",
            )
            for index in range(len(AXES))
        ],
    )
    pairs, chains, summary = score_cross_scale_replication(rows, permutations=100, seed=19)
    assert pairs == []
    assert chains == []
    assert summary["pair_summaries"][0]["match_count"] == 0
    assert summary["full_ladder_axis_shuffle_p"] == 1.0


def test_cross_scale_cli_emits_schema_valid_outputs(tmp_path: Path) -> None:
    model_entries = []
    for model, rows in ladder_rows():
        path = tmp_path / f"{model.model_id}.jsonl"
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        model_entries.append(
            {
                "model_id": model.model_id,
                "scale_rank": model.scale_rank,
                "n_layers": model.n_layers,
                "hidden_width": model.hidden_width,
                "family_axis_scores": str(path),
            }
        )
    manifest = {
        "run_id": "synthetic_cross_scale_sae",
        "models": model_entries,
        "claim_boundary": (
            "Synthetic functional replication manifest only; no feature identity, live model, consciousness, or causal claim."
        ),
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    out_dir = tmp_path / "out"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "score_cross_scale_sae_replication.py"),
            "--manifest", str(manifest_path),
            "--out-dir", str(out_dir),
            "--permutations", "250",
            "--seed", "23",
        ],
        check=True,
        cwd=ROOT,
    )
    schema_paths = {
        "pair": ROOT / "schemas" / "cross_scale_sae_pair.schema.json",
        "chain": ROOT / "schemas" / "cross_scale_sae_chain.schema.json",
        "summary": ROOT / "schemas" / "cross_scale_sae_summary.schema.json",
        "manifest": ROOT / "schemas" / "cross_scale_sae_manifest.schema.json",
    }
    schemas = {name: json.loads(path.read_text(encoding="utf-8")) for name, path in schema_paths.items()}
    Draft202012Validator(schemas["manifest"]).validate(manifest)
    pair_rows = [json.loads(line) for line in (out_dir / "functional_pair_matches.jsonl").read_text().splitlines() if line]
    chain_rows = [json.loads(line) for line in (out_dir / "full_ladder_chains.jsonl").read_text().splitlines() if line]
    summary = json.loads((out_dir / "summary.json").read_text())
    assert [error for row in pair_rows for error in Draft202012Validator(schemas["pair"]).iter_errors(row)] == []
    assert [error for row in chain_rows for error in Draft202012Validator(schemas["chain"]).iter_errors(row)] == []
    assert list(Draft202012Validator(schemas["summary"]).iter_errors(summary)) == []
