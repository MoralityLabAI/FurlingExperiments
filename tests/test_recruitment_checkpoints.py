from __future__ import annotations

import hashlib
import json
from pathlib import Path

import jsonschema
import pytest

from furling_verifiers.recruitment_checkpoints import (
    CLAIM_BOUNDARY,
    build_recruitment_checkpoint_registry,
)


ROOT = Path(__file__).resolve().parents[1]
REVISION = "1" * 40


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def _write_metadata(checkpoint_dir: Path, filename: str, revision: str = REVISION) -> None:
    path = checkpoint_dir / ".cache" / "huggingface" / "download" / f"{filename}.metadata"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"{revision}\netag\n0.0\n", encoding="utf-8")


def _fixture(
    tmp_path: Path,
    *,
    stage: str = "post_trained",
) -> tuple[dict[str, object], dict[str, object], Path, Path]:
    behavior_path = tmp_path / "model.gguf"
    behavior_path.write_bytes(b"behavior checkpoint")
    behavior_manifest = {
        "model_registry": [
            {
                "model_id": "qwen_test_q4",
                "parameter_scale_billion": 0.8,
                "model_path": str(behavior_path),
                "size_bytes": behavior_path.stat().st_size,
                "sha256": _sha256(behavior_path),
            }
        ]
    }

    checkpoint_dir = tmp_path / "hf"
    checkpoint_dir.mkdir()
    config_path = checkpoint_dir / "config.json"
    index_path = checkpoint_dir / "model.safetensors.index.json"
    shard_path = checkpoint_dir / "model.safetensors-00001-of-00001.safetensors"
    card_path = checkpoint_dir / "README.md"
    _write_json(
        config_path,
        {
            "model_type": "qwen3_5",
            "architectures": ["Qwen3_5ForConditionalGeneration"],
            "text_config": {"hidden_size": 16, "num_hidden_layers": 2},
        },
    )
    _write_json(
        index_path,
        {
            "metadata": {"total_size": 4},
            "weight_map": {"layer.weight": shard_path.name},
        },
    )
    shard_path.write_bytes(b"data")
    marker = (
        "post-trained model in the Hugging Face Transformers format"
        if stage == "post_trained"
        else "pre-trained only model in the Hugging Face Transformers format"
    )
    card_path.write_text(
        "license_link: https://huggingface.co/Qwen/Qwen-Test/blob/main/LICENSE\n"
        f"This repository contains model weights for the {marker}.\n",
        encoding="utf-8",
    )
    if stage == "post_trained":
        (checkpoint_dir / "chat_template.jinja").write_text("{{ messages }}", encoding="utf-8")
    for filename in (config_path.name, index_path.name, shard_path.name, card_path.name):
        _write_metadata(checkpoint_dir, filename)

    plan = {
        "registry_version": "recruitment_checkpoint_registry_v1",
        "behavior_manifest": "behavior.json",
        "exact_conversion_lineage_required_for_strong_cross_runtime_claim": True,
        "checkpoints": [
            {
                "behavior_model_id": "qwen_test_q4",
                "parameter_scale_billion": 0.8,
                "hf_model_id": "qwen_test_hf",
                "hf_model_path": str(checkpoint_dir),
                "source_repo_id": "Qwen/Qwen-Test",
                "declared_training_stage": stage,
                "expected_model_type": "qwen3_5",
                "expected_hidden_size": 16,
                "expected_num_hidden_layers": 2,
            }
        ],
        "claim_boundary": CLAIM_BOUNDARY,
    }
    return plan, behavior_manifest, checkpoint_dir, behavior_path


@pytest.mark.parametrize(
    ("stage", "expected_status"),
    [
        ("post_trained", "eligible_with_lineage_limitation"),
        ("base_only", "blocked_base_checkpoint"),
    ],
)
def test_checkpoint_registry_verifies_identity_without_claiming_exact_lineage(
    tmp_path: Path,
    stage: str,
    expected_status: str,
) -> None:
    plan, behavior_manifest, _, _ = _fixture(tmp_path, stage=stage)

    registry = build_recruitment_checkpoint_registry(plan, behavior_manifest)

    row = registry["checkpoints"][0]
    assert row["mechanistic_checkpoint"]["checkpoint_status"] == expected_status
    assert row["mechanistic_checkpoint"]["snapshot_revision"] == REVISION
    assert row["exact_gguf_conversion_lineage_proven"] is False
    assert registry["exact_gguf_conversion_lineage_proven"] is False
    artifact = {
        "run_id": "test",
        "generated_at_utc": "2026-07-13T00:00:00+00:00",
        **registry,
        "input_sha256": {"plan": "a" * 64, "behavior_manifest": "b" * 64},
        "outputs": {"manifest": "manifest.json"},
    }
    schema = json.loads(
        (ROOT / "schemas" / "recruitment_mechanistic_checkpoint_registry.schema.json").read_text(
            encoding="utf-8"
        )
    )
    jsonschema.validate(artifact, schema)


def test_checkpoint_registry_rejects_missing_indexed_shard(tmp_path: Path) -> None:
    plan, behavior_manifest, checkpoint_dir, _ = _fixture(tmp_path)
    (checkpoint_dir / "model.safetensors-00001-of-00001.safetensors").unlink()

    with pytest.raises(ValueError, match="missing or empty"):
        build_recruitment_checkpoint_registry(plan, behavior_manifest)


def test_checkpoint_registry_rejects_mixed_snapshot_revisions(tmp_path: Path) -> None:
    plan, behavior_manifest, checkpoint_dir, _ = _fixture(tmp_path)
    _write_metadata(checkpoint_dir, "README.md", "2" * 40)

    with pytest.raises(ValueError, match="mixed Hugging Face revisions"):
        build_recruitment_checkpoint_registry(plan, behavior_manifest)


def test_checkpoint_registry_rejects_unsubstantiated_training_stage(tmp_path: Path) -> None:
    plan, behavior_manifest, checkpoint_dir, _ = _fixture(tmp_path)
    (checkpoint_dir / "README.md").write_text(
        "license_link: https://huggingface.co/Qwen/Qwen-Test/blob/main/LICENSE\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="does not support declared training stage"):
        build_recruitment_checkpoint_registry(plan, behavior_manifest)


def test_checkpoint_registry_rejects_changed_behavior_hash(tmp_path: Path) -> None:
    plan, behavior_manifest, _, behavior_path = _fixture(tmp_path)
    behavior_path.write_bytes(b"changed")

    with pytest.raises(ValueError, match="size changed"):
        build_recruitment_checkpoint_registry(plan, behavior_manifest)
