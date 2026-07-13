from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_CONDITION_KEYS = {
    "relationship_level",
    "biography_level",
    "self_reference_level",
    "theme",
    "complexity_id",
    "flow_policy",
    "flow_controller_version",
    "closure_branch_category",
}


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _pair(row: dict[str, Any]) -> tuple[str, int]:
    return str(row["blind_id"]), int(row["target_turn_index"])


def assign_blind_splits(index_rows: list[dict[str, Any]], split_seed: int) -> dict[str, str]:
    unit_by_blind: dict[str, str] = {}
    for row in index_rows:
        blind_id = str(row["blind_id"])
        unit_type = str(row["unit_type"])
        if blind_id in unit_by_blind and unit_by_blind[blind_id] != unit_type:
            raise ValueError(f"blind task spans multiple unit types: {blind_id}")
        unit_by_blind[blind_id] = unit_type
    by_unit: dict[str, list[str]] = {}
    for blind_id, unit_type in unit_by_blind.items():
        by_unit.setdefault(unit_type, []).append(blind_id)
    split_by_blind: dict[str, str] = {}
    for unit_type, blind_ids in sorted(by_unit.items()):
        ordered = sorted(
            blind_ids,
            key=lambda value: hashlib.sha256(f"{split_seed}:{unit_type}:{value}".encode("utf-8")).hexdigest(),
        )
        if len(ordered) < 3:
            raise ValueError(f"unit type {unit_type} has fewer than three blind tasks")
        validation_count = max(1, round(len(ordered) * 0.2))
        confirmation_count = max(1, round(len(ordered) * 0.2))
        discovery_count = len(ordered) - validation_count - confirmation_count
        if discovery_count < 1:
            raise ValueError(f"unit type {unit_type} cannot support three disjoint splits")
        for blind_id in ordered[:discovery_count]:
            split_by_blind[blind_id] = "discovery"
        for blind_id in ordered[discovery_count : discovery_count + validation_count]:
            split_by_blind[blind_id] = "validation"
        for blind_id in ordered[discovery_count + validation_count :]:
            split_by_blind[blind_id] = "confirmation"
    return split_by_blind


def build_primary_proxy_sidecar(
    index_rows: list[dict[str, Any]],
    annotations: list[dict[str, Any]],
    *,
    split_seed: int,
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    annotation_by_pair = {_pair(row): row for row in annotations}
    if len(annotation_by_pair) != len(annotations):
        raise ValueError("primary annotations contain duplicate target pairs")
    index_pairs = {_pair(row) for row in index_rows}
    if set(annotation_by_pair) != index_pairs:
        raise ValueError("primary annotations and activation index require exact target-pair coverage")
    split_by_blind = assign_blind_splits(index_rows, split_seed)
    sidecar: list[dict[str, Any]] = []
    for row in index_rows:
        annotation = dict(annotation_by_pair[_pair(row)])
        conditions = {
            "split": split_by_blind[str(row["blind_id"])],
            "model_id": row.get("model_id"),
            "unit_type": row.get("unit_type"),
            "mixer_type": row.get("mixer_type"),
            "topic_id": row.get("blind_id"),
            "scenario_id": row.get("blind_id"),
            "prompt_tokens": row.get("full_token_count"),
            "token_start": row.get("target_token_start"),
            "token_count": row.get("target_token_count"),
            "prompt_chars": row.get("context_character_count"),
            "response_chars": row.get("target_character_count"),
            "assistant_turn_position": row.get("assistant_turn_position"),
            "source_assistant_position_fraction": row.get("assistant_position_fraction"),
            "source_is_terminal_assistant": row.get("is_terminal_assistant_turn"),
            "is_terminal_assistant_turn": row.get("is_terminal_assistant_turn"),
            "source_is_terminal_assistant": row.get("is_terminal_assistant_turn"),
        }
        leaked = sorted(set(conditions) & FORBIDDEN_CONDITION_KEYS)
        if leaked:
            raise ValueError(f"primary proxy sidecar leaked sealed condition fields: {leaked}")
        sidecar.append(
            {
                "label_sidecar_id": str(row["label_sidecar_id"]),
                "blind_id": str(row["blind_id"]),
                "target_turn_index": int(row["target_turn_index"]),
                "label_status": "primary_model_proxy",
                "human_calibration_complete": False,
                "condition_key_read": False,
                "conditions": conditions,
                "annotation": annotation,
            }
        )
    return sidecar, split_by_blind


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a sealed exploratory sidecar from primary blind annotations.")
    parser.add_argument("--capture-summary", type=Path, required=True)
    parser.add_argument("--primary-annotations", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--layer", type=int, default=23)
    parser.add_argument("--split-seed", type=int, default=314159)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    summary = read_json(args.capture_summary)
    raw_index = summary["outputs"]["self_mode_vector_index_by_layer"][str(args.layer)]
    index_path = Path(raw_index)
    if not index_path.is_absolute():
        index_path = ROOT / index_path
    index_rows = read_jsonl(index_path)
    annotations = read_jsonl(args.primary_annotations)
    sidecar, split_by_blind = build_primary_proxy_sidecar(index_rows, annotations, split_seed=args.split_seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    sidecar_path = args.out_dir / "primary_proxy_sidecar.jsonl"
    write_jsonl(sidecar_path, sidecar)
    write_json(
        args.out_dir / "manifest.json",
        {
            "run_id": args.run_id,
            "status": "completed",
            "generated_at_utc": datetime.now(UTC).isoformat(),
            "label_status": "primary_model_proxy",
            "human_calibration_complete": False,
            "condition_key_read": False,
            "capture_rows": len(index_rows),
            "annotation_rows": len(annotations),
            "blind_task_count": len(split_by_blind),
            "split_seed": args.split_seed,
            "split_task_counts": dict(sorted(Counter(split_by_blind.values()).items())),
            "split_row_counts": dict(sorted(Counter(row["conditions"]["split"] for row in sidecar).items())),
            "response_mode_counts": dict(sorted(Counter(row["annotation"]["response_mode"] for row in sidecar).items())),
            "response_mode_split_counts": {
                split: dict(
                    sorted(
                        Counter(
                            row["annotation"]["response_mode"]
                            for row in sidecar
                            if row["conditions"]["split"] == split
                        ).items()
                    )
                )
                for split in ("discovery", "validation", "confirmation")
            },
            "capture_summary": str(args.capture_summary),
            "capture_summary_sha256": file_sha256(args.capture_summary),
            "activation_index": str(index_path),
            "activation_index_sha256": file_sha256(index_path),
            "primary_annotations": str(args.primary_annotations),
            "primary_annotations_sha256": file_sha256(args.primary_annotations),
            "sidecar": str(sidecar_path),
            "sidecar_sha256": file_sha256(sidecar_path),
            "forbidden_condition_keys_present": False,
            "permitted_use": "exploratory observed-axis scoring with all SAE/VPD promotion sealed",
            "claim_boundary": "Condition-hidden primary-model behavioral proxies only. No human calibration, condition-key unblinding, semantic ground truth, self-model, consciousness, or causal VPD claim.",
        },
    )
    print(f"built {len(sidecar)} primary-proxy sidecar rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
