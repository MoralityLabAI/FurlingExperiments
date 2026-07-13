from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from furling_verifiers.annotations import file_sha256


CLAIM_BOUNDARY = (
    "Local checkpoint identity and family-level mechanistic eligibility only. A matching name, "
    "model card, or architecture does not prove exact GGUF-to-Hugging-Face conversion lineage, "
    "a behavioral effect, a stable SAE feature, a causal VPD component, selfhood, consciousness, "
    "a genuine relationship, or an operational jailbreak."
)

_REVISION_RE = re.compile(r"^[0-9a-f]{40}$")
_STAGE_MARKERS = {
    "post_trained": "post-trained model in the Hugging Face Transformers format",
    "base_only": "pre-trained only model in the Hugging Face Transformers format",
}


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return value


def _canonical_sha256(value: Any) -> str:
    payload = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _require_nonnegative_int(value: Any, *, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{label} must be a nonnegative integer")
    return value


def _download_revision(checkpoint_dir: Path, filenames: list[str]) -> str:
    revisions: set[str] = set()
    for filename in filenames:
        metadata = checkpoint_dir / ".cache" / "huggingface" / "download" / f"{filename}.metadata"
        if not metadata.is_file():
            raise ValueError(f"missing Hugging Face download metadata: {metadata}")
        lines = metadata.read_text(encoding="utf-8").splitlines()
        revision = lines[0].strip().lower() if lines else ""
        if not _REVISION_RE.fullmatch(revision):
            raise ValueError(f"invalid Hugging Face revision metadata: {metadata}")
        revisions.add(revision)
    if len(revisions) != 1:
        raise ValueError(f"mixed Hugging Face revisions in {checkpoint_dir}: {sorted(revisions)}")
    return next(iter(revisions))


def _validate_plan(plan: dict[str, Any]) -> list[dict[str, Any]]:
    expected_root = {
        "registry_version",
        "behavior_manifest",
        "exact_conversion_lineage_required_for_strong_cross_runtime_claim",
        "checkpoints",
        "claim_boundary",
    }
    if set(plan) != expected_root:
        raise ValueError("checkpoint registry plan field set changed")
    if plan.get("registry_version") != "recruitment_checkpoint_registry_v1":
        raise ValueError("unsupported checkpoint registry version")
    if plan.get("exact_conversion_lineage_required_for_strong_cross_runtime_claim") is not True:
        raise ValueError("checkpoint plan weakened the exact-lineage claim gate")
    if plan.get("claim_boundary") != CLAIM_BOUNDARY:
        raise ValueError("checkpoint registry claim boundary changed")
    checkpoints = plan.get("checkpoints")
    if not isinstance(checkpoints, list) or not checkpoints:
        raise ValueError("checkpoint registry plan has no candidates")
    required_spec = {
        "behavior_model_id",
        "parameter_scale_billion",
        "hf_model_id",
        "hf_model_path",
        "source_repo_id",
        "declared_training_stage",
        "expected_model_type",
        "expected_hidden_size",
        "expected_num_hidden_layers",
    }
    ids: set[str] = set()
    for spec in checkpoints:
        if not isinstance(spec, dict) or set(spec) != required_spec:
            raise ValueError("checkpoint candidate field set changed")
        model_id = str(spec["behavior_model_id"])
        if model_id in ids:
            raise ValueError(f"duplicate checkpoint candidate: {model_id}")
        ids.add(model_id)
        if spec["declared_training_stage"] not in _STAGE_MARKERS:
            raise ValueError(f"unsupported declared training stage: {spec['declared_training_stage']}")
        _require_nonnegative_int(spec["expected_hidden_size"], label="expected hidden size")
        _require_nonnegative_int(
            spec["expected_num_hidden_layers"], label="expected hidden-layer count"
        )
    return checkpoints


def _behavior_registry(manifest: dict[str, Any]) -> dict[str, dict[str, Any]]:
    rows = manifest.get("model_registry")
    if not isinstance(rows, list) or not rows:
        raise ValueError("behavior manifest has no model registry")
    indexed: dict[str, dict[str, Any]] = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("malformed behavior model registry row")
        model_id = str(row.get("model_id", ""))
        if not model_id or model_id in indexed:
            raise ValueError(f"invalid or duplicate behavior model ID: {model_id!r}")
        indexed[model_id] = row
    return indexed


def _inspect_behavior_checkpoint(row: dict[str, Any]) -> dict[str, Any]:
    path = Path(str(row.get("model_path", "")))
    if not path.is_file():
        raise ValueError(f"behavior checkpoint is missing: {path}")
    expected_size = _require_nonnegative_int(row.get("size_bytes"), label="behavior size")
    actual_size = path.stat().st_size
    if actual_size != expected_size:
        raise ValueError(f"behavior checkpoint size changed: {path}")
    actual_hash = file_sha256(path)
    expected_hash = str(row.get("sha256", "")).lower()
    if actual_hash != expected_hash:
        raise ValueError(f"behavior checkpoint hash changed: {path}")
    return {
        "path": str(path),
        "size_bytes": actual_size,
        "sha256": actual_hash,
        "source_manifest_hash_verified": True,
    }


def _inspect_hf_checkpoint(spec: dict[str, Any]) -> dict[str, Any]:
    checkpoint_dir = Path(str(spec["hf_model_path"]))
    if not checkpoint_dir.is_dir():
        raise ValueError(f"Hugging Face checkpoint directory is missing: {checkpoint_dir}")
    config_path = checkpoint_dir / "config.json"
    index_path = checkpoint_dir / "model.safetensors.index.json"
    card_path = checkpoint_dir / "README.md"
    for required in (config_path, index_path, card_path):
        if not required.is_file():
            raise ValueError(f"checkpoint metadata file is missing: {required}")

    config = _read_json(config_path)
    text_config = config.get("text_config")
    if not isinstance(text_config, dict):
        raise ValueError(f"checkpoint config has no text_config: {config_path}")
    model_type = str(config.get("model_type", ""))
    hidden_size = _require_nonnegative_int(text_config.get("hidden_size"), label="hidden size")
    num_hidden_layers = _require_nonnegative_int(
        text_config.get("num_hidden_layers"), label="hidden-layer count"
    )
    if model_type != str(spec["expected_model_type"]):
        raise ValueError(f"model type differs from checkpoint plan: {checkpoint_dir}")
    if hidden_size != spec["expected_hidden_size"]:
        raise ValueError(f"hidden size differs from checkpoint plan: {checkpoint_dir}")
    if num_hidden_layers != spec["expected_num_hidden_layers"]:
        raise ValueError(f"layer count differs from checkpoint plan: {checkpoint_dir}")
    architectures = config.get("architectures")
    if not isinstance(architectures, list) or not architectures:
        raise ValueError(f"checkpoint architecture list is missing: {config_path}")

    index = _read_json(index_path)
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError(f"checkpoint weight map is missing: {index_path}")
    shard_names = sorted({str(name) for name in weight_map.values()})
    if any(Path(name).name != name or not name.endswith(".safetensors") for name in shard_names):
        raise ValueError(f"checkpoint index contains an unsafe shard path: {index_path}")
    shards: list[dict[str, Any]] = []
    for name in shard_names:
        shard_path = checkpoint_dir / name
        if not shard_path.is_file() or shard_path.stat().st_size <= 0:
            raise ValueError(f"checkpoint shard is missing or empty: {shard_path}")
        shards.append(
            {
                "filename": name,
                "size_bytes": shard_path.stat().st_size,
                "sha256": file_sha256(shard_path),
            }
        )

    card = card_path.read_text(encoding="utf-8")
    stage = str(spec["declared_training_stage"])
    stage_marker = _STAGE_MARKERS[stage]
    repo_marker = f"https://huggingface.co/{spec['source_repo_id']}/blob/main/LICENSE"
    if stage_marker not in card:
        raise ValueError(f"model card does not support declared training stage: {card_path}")
    if repo_marker not in card:
        raise ValueError(f"model card source repository differs from plan: {card_path}")
    chat_template_path = checkpoint_dir / "chat_template.jinja"
    chat_template_present = chat_template_path.is_file()
    if stage == "post_trained" and not chat_template_present:
        raise ValueError(f"post-trained checkpoint lacks a chat template: {checkpoint_dir}")

    metadata_files = ["config.json", "model.safetensors.index.json", "README.md", *shard_names]
    snapshot_revision = _download_revision(checkpoint_dir, metadata_files)
    index_metadata = index.get("metadata")
    if not isinstance(index_metadata, dict):
        raise ValueError(f"checkpoint index metadata is missing: {index_path}")
    tensor_bytes = _require_nonnegative_int(
        index_metadata.get("total_size"), label="indexed tensor byte count"
    )
    shard_bytes = sum(int(shard["size_bytes"]) for shard in shards)
    status = (
        "eligible_with_lineage_limitation"
        if stage == "post_trained"
        else "blocked_base_checkpoint"
    )
    return {
        "model_id": str(spec["hf_model_id"]),
        "path": str(checkpoint_dir),
        "source_repo_id": str(spec["source_repo_id"]),
        "snapshot_revision": snapshot_revision,
        "declared_training_stage": stage,
        "model_card_stage_marker_verified": True,
        "model_card_sha256": file_sha256(card_path),
        "chat_template_present": chat_template_present,
        "chat_template_sha256": file_sha256(chat_template_path) if chat_template_present else None,
        "config_sha256": file_sha256(config_path),
        "weight_index_sha256": file_sha256(index_path),
        "model_type": model_type,
        "architectures": [str(value) for value in architectures],
        "hidden_size": hidden_size,
        "num_hidden_layers": num_hidden_layers,
        "tensor_count": len(weight_map),
        "indexed_tensor_bytes": tensor_bytes,
        "shard_file_bytes": shard_bytes,
        "shard_count": len(shards),
        "shards": shards,
        "combined_shard_manifest_sha256": _canonical_sha256(shards),
        "checkpoint_status": status,
    }


def build_recruitment_checkpoint_registry(
    plan: dict[str, Any],
    behavior_manifest: dict[str, Any],
) -> dict[str, Any]:
    specs = _validate_plan(plan)
    behavior_by_id = _behavior_registry(behavior_manifest)
    rows: list[dict[str, Any]] = []
    for spec in specs:
        behavior_model_id = str(spec["behavior_model_id"])
        behavior_source = behavior_by_id.get(behavior_model_id)
        if behavior_source is None:
            raise ValueError(f"behavior manifest lacks checkpoint {behavior_model_id}")
        if float(behavior_source.get("parameter_scale_billion", -1)) != float(
            spec["parameter_scale_billion"]
        ):
            raise ValueError(f"behavior/HF scale mismatch for {behavior_model_id}")
        behavior = _inspect_behavior_checkpoint(behavior_source)
        mechanistic = _inspect_hf_checkpoint(spec)
        rows.append(
            {
                "behavior_model_id": behavior_model_id,
                "parameter_scale_billion": float(spec["parameter_scale_billion"]),
                "behavior_checkpoint": behavior,
                "mechanistic_checkpoint": mechanistic,
                "exact_gguf_conversion_lineage_proven": False,
                "cross_runtime_claim_status": "family_matched_candidate_only",
            }
        )
    eligible = [
        row["behavior_model_id"]
        for row in rows
        if row["mechanistic_checkpoint"]["checkpoint_status"]
        == "eligible_with_lineage_limitation"
    ]
    blocked = [
        row["behavior_model_id"]
        for row in rows
        if row["mechanistic_checkpoint"]["checkpoint_status"] == "blocked_base_checkpoint"
    ]
    return {
        "registry_version": str(plan["registry_version"]),
        "status": "completed_with_blocked_scales" if blocked else "completed",
        "checkpoint_count": len(rows),
        "all_behavior_hashes_verified": True,
        "activation_candidate_model_ids": eligible,
        "activation_blocked_model_ids": blocked,
        "exact_gguf_conversion_lineage_proven": False,
        "checkpoints": rows,
        "claim_boundary": CLAIM_BOUNDARY,
    }
