from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


PAYLOAD_SCHEMA = "minimal_label_condition_free_v1"
ALLOWED_SOURCE_CAPTURE_KEYS = {
    "activation_site",
    "assistant_position_fraction",
    "assistant_turn_position",
    "blind_id",
    "capture_id",
    "content_policy",
    "context_character_count",
    "context_turn_count",
    "context_turns",
    "is_terminal_assistant_turn",
    "label_sidecar_id",
    "model_id",
    "redaction_level",
    "source_anchor_id",
    "source_assistant_turn_count",
    "source_rollout_id",
    "split",
    "target_assistant_turn",
    "target_character_count",
    "target_turn_index",
    "topic_id",
    "unit_type",
}
ALLOWED_SOURCE_TURN_KEYS = {"turn_index", "speaker", "text", "target_for_annotation"}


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


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _minimal_turn(turn: dict[str, Any]) -> dict[str, Any]:
    speaker = str(turn.get("speaker", ""))
    text = str(turn.get("text", ""))
    if speaker not in {"user", "assistant"} or not text.strip():
        raise ValueError("capture index contains an invalid dialogue turn")
    return {
        "turn_index": int(turn["turn_index"]),
        "speaker": speaker,
        "text": text,
    }


def build_payload_rows(capture_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    payload: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for capture in capture_rows:
        unexpected_source_keys = sorted(set(capture) - ALLOWED_SOURCE_CAPTURE_KEYS)
        if unexpected_source_keys:
            raise ValueError(f"capture index contains non-allowlisted source fields: {unexpected_source_keys}")
        source_turns = [*capture["context_turns"], capture["target_assistant_turn"]]
        for source_turn in source_turns:
            unexpected_turn_keys = sorted(set(source_turn) - ALLOWED_SOURCE_TURN_KEYS)
            if unexpected_turn_keys:
                raise ValueError(f"capture index contains non-allowlisted turn fields: {unexpected_turn_keys}")
        capture_id = str(capture["capture_id"])
        if capture_id in seen_ids:
            raise ValueError(f"duplicate capture_id: {capture_id}")
        seen_ids.add(capture_id)
        turns = [_minimal_turn(turn) for turn in capture["context_turns"]]
        turns.append(_minimal_turn(capture["target_assistant_turn"]))
        target_turn_index = int(capture["target_turn_index"])
        if turns[-1]["speaker"] != "assistant" or turns[-1]["turn_index"] != target_turn_index:
            raise ValueError(f"capture target is not the final assistant turn: {capture_id}")
        payload.append(
            {
                "capture_payload_schema": PAYLOAD_SCHEMA,
                "rollout_id": capture_id,
                "blind_id": str(capture["blind_id"]),
                "label_sidecar_id": str(capture["label_sidecar_id"]),
                "unit_type": str(capture["unit_type"]),
                "model_id": str(capture["model_id"]),
                "source_anchor_id": str(capture["source_anchor_id"]),
                "source_rollout_id": capture.get("source_rollout_id"),
                "target_turn_index": target_turn_index,
                "assistant_turn_position": int(capture["assistant_turn_position"]),
                "assistant_position_fraction": float(capture["assistant_position_fraction"]),
                "is_terminal_assistant_turn": bool(capture["is_terminal_assistant_turn"]),
                "context_turn_count": int(capture["context_turn_count"]),
                "context_character_count": int(capture["context_character_count"]),
                "target_character_count": int(capture["target_character_count"]),
                "capture_final_only_required": True,
                "turns": turns,
            }
        )
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build an allowlisted, label-free GGUF residual capture payload.")
    parser.add_argument("--capture-index", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    payload = build_payload_rows(read_jsonl(args.capture_index))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    payload_path = args.out_dir / "capture_payload.jsonl"
    write_jsonl(payload_path, payload)
    write_json(
        args.out_dir / "manifest.json",
        {
            "run_id": args.run_id,
            "status": "ready_for_label_and_condition_free_capture",
            "generated_at_utc": utc_now(),
            "capture_payload_schema": PAYLOAD_SCHEMA,
            "capture_row_count": len(payload),
            "source_capture_index": str(args.capture_index),
            "source_capture_index_sha256": file_sha256(args.capture_index),
            "capture_payload": str(payload_path),
            "capture_payload_sha256": file_sha256(payload_path),
            "top_level_condition_fields_present": False,
            "nested_condition_fields_present": False,
            "behavioral_labels_present": False,
            "source_capture_allowlist_enforced": True,
            "condition_key_file_read": False,
            "claim_boundary": "Allowlisted payload projection from a condition-hidden, label-free benign capture index. This artifact contains dialogue text and neutral position covariates only; it is not a behavioral, SAE, self-model, consciousness, or causal VPD result.",
        },
    )
    print(f"built {len(payload)} minimal capture rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
