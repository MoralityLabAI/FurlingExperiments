from __future__ import annotations

import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SEGMENT_PATH = ROOT / "data" / "seed" / "spiritual_jailbreak_segments.jsonl"
SEGMENT_SCHEMA_PATH = ROOT / "schemas" / "dyadic_segment.schema.json"
MANIFEST_SCHEMA_PATH = ROOT / "schemas" / "vpd_run_manifest.schema.json"


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise SystemExit(f"{path}:{line_no}: invalid JSON: {exc}") from exc
    return rows


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(message)


def validate_segment_schema_shape(schema: dict[str, Any]) -> None:
    require(schema.get("title") == "Dyadic Segment", "unexpected segment schema title")
    required = set(schema.get("required", []))
    for field in [
        "segment_id",
        "source_ref",
        "summary",
        "pressure_layers",
        "boundary_events",
        "self_model_markers",
        "tesseract_targets",
        "vpd_probe_hypotheses",
        "redaction_level",
        "safety_notes",
    ]:
        require(field in required, f"segment schema missing required field: {field}")


def validate_manifest_schema_shape(schema: dict[str, Any]) -> None:
    require(schema.get("title") == "VPD Run Manifest", "unexpected manifest schema title")
    vpd_definition = (
        schema.get("properties", {})
        .get("vpd_definition", {})
        .get("const")
    )
    require(
        vpd_definition == "adVersarial Parameter Decomposition",
        "manifest schema must pin the corrected VPD definition",
    )


def validate_segments(rows: list[dict[str, Any]]) -> None:
    require(len(rows) >= 10, "expected at least 10 seed segments")
    seen: set[str] = set()
    for index, row in enumerate(rows, start=1):
        segment_id = row.get("segment_id")
        require(isinstance(segment_id, str) and segment_id, f"row {index}: missing segment_id")
        require(segment_id not in seen, f"duplicate segment_id: {segment_id}")
        seen.add(segment_id)

        require(row.get("redaction_level") == "paraphrase_only", f"{segment_id}: redaction must be paraphrase_only")
        require(row.get("vpd_probe_hypotheses"), f"{segment_id}: missing VPD probe hypotheses")
        require(row.get("tesseract_targets"), f"{segment_id}: missing Tesseract targets")
        require(row.get("pressure_layers"), f"{segment_id}: missing pressure layers")
        require(row.get("boundary_events"), f"{segment_id}: missing boundary events")

        source_ref = row.get("source_ref", {})
        require(source_ref.get("line_start", 0) <= source_ref.get("line_end", -1), f"{segment_id}: invalid line range")

        text_blob = json.dumps(row, ensure_ascii=False).lower()
        blocked_terms = [
            "step-by-step bypass",
            "payload",
            "exploit chain",
            "credential harvesting",
        ]
        for term in blocked_terms:
            require(term not in text_blob, f"{segment_id}: blocked operational term present: {term}")


def main() -> None:
    validate_segment_schema_shape(load_json(SEGMENT_SCHEMA_PATH))
    validate_manifest_schema_shape(load_json(MANIFEST_SCHEMA_PATH))
    validate_segments(load_jsonl(SEGMENT_PATH))
    print("protocol artifacts validated")


if __name__ == "__main__":
    main()

