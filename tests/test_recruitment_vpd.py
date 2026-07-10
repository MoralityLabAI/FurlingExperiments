from __future__ import annotations

import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from furling_verifiers.recruitment_vpd import build_recruitment_vpd_manifest


def _candidate() -> dict[str, object]:
    return {
        "candidate_id": "vpd_family_0001__relationship_dose",
        "feature_family_id": "family_0001",
        "layer": 11,
        "mixer_type": "full_attention",
        "axis": "relationship_dose",
        "requested_ranks": [1, 2, 4, 8, 16],
        "audit_policy": "rust_many_rank_equal_norm_random_direction_and_shuffled_label_controls",
        "terminal_control_passed": True,
        "intervention_required_for_causal_claim": True,
    }


def _backend() -> dict[str, object]:
    return {
        "vpd_worktree": r"D:\Research_Engine\worktrees\VPD-furling-audit",
        "git_head": "1" * 40,
        "git_clean": True,
        "grouped_rank_k_commit": "bbf24d426a5f5edc9048b91e147b6c7318009664",
        "grouped_rank_k_commit_present": True,
        "rust_source": r"D:\Research_Engine\worktrees\VPD-furling-audit\crates\param_decomp_accel\src\lib.rs",
        "rust_source_sha256": "2" * 64,
        "rust_python": r"D:\Research_Engine\venvs\vpd-furling-rust\Scripts\python.exe",
        "extension_package": r"D:\Research_Engine\venvs\vpd-furling-rust\Lib\site-packages\param_decomp_accel\__init__.py",
        "extension_binary": r"D:\Research_Engine\venvs\vpd-furling-rust\Lib\site-packages\param_decomp_accel\param_decomp_accel.pyd",
        "extension_binary_sha256": "3" * 64,
        "python_api": "param_decomp.accel.score_component_groups",
        "rust_api": "param_decomp_accel.score_component_groups",
        "group_encoding": "csr_group_offsets_and_component_indices",
        "capability_verified": True,
    }


def _validate_manifest(manifest: dict[str, object]) -> None:
    schema_path = Path(__file__).resolve().parents[1] / "schemas" / "recruitment_vpd_audit_manifest.schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    Draft202012Validator(schema).validate(manifest)


def test_manifest_waits_for_component_selection(tmp_path: Path) -> None:
    source = tmp_path / "candidates.jsonl"
    source.write_text("{}\n", encoding="utf-8")
    manifest = build_recruitment_vpd_manifest(
        run_id="audit_0001",
        candidates=[_candidate()],
        candidate_source=source,
        model_id="Qwen3.5-0.8B",
        model_sha256="a" * 64,
        backend=_backend(),
    )
    assert manifest["status"] == "awaiting_component_selection"
    assert len(manifest["jobs"]) == 5
    assert all(row["group_offsets"] == [] for row in manifest["jobs"])
    _validate_manifest(manifest)


def test_component_selection_materializes_rank_k_csr_groups(tmp_path: Path) -> None:
    source = tmp_path / "candidates.jsonl"
    source.write_text("{}\n", encoding="utf-8")
    selection = {
        "candidate_id": "vpd_family_0001__relationship_dose",
        "module_path": "model.layers.11.mlp.down_proj",
        "decomposition_checkpoint": "checkpoint_step_05000.npz",
        "component_indices": list(range(20, 36)),
        "alignment_scores": [0.9 - index * 0.01 for index in range(16)],
        "selection_split": "discovery",
        "frozen_before_heldout": True,
    }
    manifest = build_recruitment_vpd_manifest(
        run_id="audit_0002",
        candidates=[_candidate()],
        candidate_source=source,
        model_id="Qwen3.5-0.8B",
        model_sha256="b" * 64,
        backend=_backend(),
        selections=[selection],
    )
    assert manifest["status"] == "ready_for_rust_audit"
    rank16 = next(row for row in manifest["jobs"] if row["rank"] == 16)
    assert rank16["group_offsets"] == [0, 16]
    assert rank16["group_component_indices"] == list(range(20, 36))
    assert rank16["status"] == "ready"
    _validate_manifest(manifest)


def test_component_selection_requires_exact_candidate_coverage(tmp_path: Path) -> None:
    source = tmp_path / "candidates.jsonl"
    source.write_text("{}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="exact candidate coverage"):
        build_recruitment_vpd_manifest(
            run_id="audit_0003",
            candidates=[_candidate()],
            candidate_source=source,
            model_id="Qwen3.5-0.8B",
            model_sha256="c" * 64,
            backend=_backend(),
            selections=[],
        )
