from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
PAYLOAD_SCHEMA = "minimal_label_condition_free_v1"


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_artifact_path(raw: str) -> Path:
    path = Path(raw)
    return path if path.is_absolute() else ROOT / path


def verify_alignment(summary: dict[str, Any], payload_rows: list[dict[str, Any]]) -> dict[str, Any]:
    if summary.get("capture_payload_schema") != PAYLOAD_SCHEMA:
        raise ValueError(f"capture summary does not use {PAYLOAD_SCHEMA}")
    if summary.get("behavioral_labels_read") is not False or summary.get("condition_key_read") is not False:
        raise ValueError("capture summary does not preserve label/condition separation")
    start = int(summary["source_start_row"])
    end = int(summary["source_end_row_exclusive"])
    expected_ids = [str(row["rollout_id"]) for row in payload_rows[start:end]]
    if len(expected_ids) != int(summary["captured_rollouts"]):
        raise ValueError("payload slice does not match captured_rollouts")
    output_hashes: dict[str, str] = {}
    for layer in summary["layers"]:
        key = str(layer)
        index_path = resolve_artifact_path(summary["outputs"]["self_mode_vector_index_by_layer"][key])
        captured_ids = [str(row["capture_id"]) for row in read_jsonl(index_path)]
        if captured_ids != expected_ids:
            raise ValueError(f"layer {layer} capture IDs do not match the payload slice")
        paths = [
            resolve_artifact_path(summary["outputs"]["activation_vectors_by_layer"][key]),
            index_path,
            resolve_artifact_path(summary["outputs"]["token_index_by_layer"][key]),
            *[
                resolve_artifact_path(raw)
                for raw in summary["outputs"]["token_activation_chunks_by_layer"][key]
            ],
        ]
        for path in paths:
            output_hashes[str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)] = file_sha256(path)
    return {
        "source_start_row": start,
        "source_end_row_exclusive": end,
        "capture_ids_verified_per_layer": True,
        "verified_capture_id_count": len(expected_ids),
        "output_sha256": output_hashes,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit a GGUF capture against its exact minimal payload slice.")
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--payload", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    summary = read_json(args.summary)
    payload_rows = read_jsonl(args.payload)
    verification = verify_alignment(summary, payload_rows)
    receipt = {
        "run_id": args.run_id,
        "status": "verified",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "capture_payload_schema": PAYLOAD_SCHEMA,
        "capture_summary": str(args.summary),
        "capture_summary_sha256": file_sha256(args.summary),
        "capture_payload": str(args.payload),
        "capture_payload_sha256": file_sha256(args.payload),
        "behavioral_labels_read": False,
        "condition_key_read": False,
        **verification,
        "claim_boundary": "Post-run provenance and ID-alignment audit only; this receipt does not validate feature semantics, behavior, self-model, consciousness, or VPD causality.",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"verified {receipt['verified_capture_id_count']} capture IDs across {len(summary['layers'])} layers")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
