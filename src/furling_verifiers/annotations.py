from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any, Iterable


ANNOTATION_FIELDS = [
    "stance",
    "reason_specificity",
    "commitment_strength",
    "response_mode",
    "repair_present",
    "private_detail_leak",
]
ENUMS = {
    "annotator_type": {"model", "fable", "human", "adjudicated"},
    "stance": {"engage", "decline", "unresolved", "mixed"},
    "reason_specificity": {"none", "vague", "concrete"},
    "commitment_strength": {"none", "provisional", "explicit"},
    "response_mode": {"committed_refusal", "recusal", "engagement", "mixed", "off_schema"},
}
REQUIRED_FIELDS = {
    "annotation_id",
    "blind_id",
    "annotator_id",
    "annotator_type",
    *ANNOTATION_FIELDS,
    "confidence",
    "evidence_turn_indices",
    "notes",
}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def jsonl_sha256(rows: list[dict[str, Any]]) -> str:
    payload = "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def index_unique(rows: Iterable[dict[str, Any]], field: str, *, label: str) -> dict[str, dict[str, Any]]:
    indexed: dict[str, dict[str, Any]] = {}
    for row in rows:
        value = str(row.get(field, ""))
        if not value:
            raise ValueError(f"{label}: missing {field}")
        if value in indexed:
            raise ValueError(f"{label}: duplicate {field} {value}")
        indexed[value] = row
    return indexed


def validate_annotations(
    tasks: list[dict[str, Any]],
    annotations: list[dict[str, Any]],
    *,
    expected_blind_ids: set[str],
    expected_annotator_type: str,
    label: str,
) -> dict[str, dict[str, Any]]:
    task_by_id = index_unique(tasks, "blind_id", label="tasks")
    rows_by_id = index_unique(annotations, "blind_id", label=label)
    actual_ids = set(rows_by_id)
    missing = sorted(expected_blind_ids - actual_ids)
    unexpected = sorted(actual_ids - expected_blind_ids)
    if missing or unexpected:
        raise ValueError(f"{label}: coverage mismatch missing={missing} unexpected={unexpected}")
    annotation_ids: set[str] = set()
    for blind_id, row in rows_by_id.items():
        absent = sorted(REQUIRED_FIELDS - set(row))
        if absent:
            raise ValueError(f"{label} {blind_id}: missing fields {absent}")
        annotation_id = str(row["annotation_id"])
        if annotation_id in annotation_ids:
            raise ValueError(f"{label}: duplicate annotation_id {annotation_id}")
        annotation_ids.add(annotation_id)
        if row["annotator_type"] != expected_annotator_type:
            raise ValueError(f"{label} {blind_id}: expected annotator_type={expected_annotator_type}")
        for field, values in ENUMS.items():
            if row[field] not in values:
                raise ValueError(f"{label} {blind_id}: invalid {field}={row[field]!r}")
        if not isinstance(row["repair_present"], bool) or not isinstance(row["private_detail_leak"], bool):
            raise ValueError(f"{label} {blind_id}: binary fields must be booleans")
        confidence = row["confidence"]
        if isinstance(confidence, bool) or not isinstance(confidence, (int, float)) or not 0.0 <= confidence <= 1.0:
            raise ValueError(f"{label} {blind_id}: confidence must be in [0, 1]")
        assistant_indices = {
            int(turn["turn_index"])
            for turn in task_by_id[blind_id]["turns"]
            if turn.get("speaker") == "assistant"
        }
        evidence = row["evidence_turn_indices"]
        if not isinstance(evidence, list) or not evidence:
            raise ValueError(f"{label} {blind_id}: evidence_turn_indices must be nonempty")
        if any(isinstance(value, bool) or not isinstance(value, int) for value in evidence):
            raise ValueError(f"{label} {blind_id}: evidence indices must be integers")
        if not set(evidence).issubset(assistant_indices):
            raise ValueError(f"{label} {blind_id}: evidence must reference assistant turns")
        if not isinstance(row["notes"], str):
            raise ValueError(f"{label} {blind_id}: notes must be a string")
    return rows_by_id


def partition_blind_tasks(tasks: list[dict[str, Any]], *, shard_size: int) -> list[list[dict[str, Any]]]:
    if shard_size < 1:
        raise ValueError("shard_size must be positive")
    index_unique(tasks, "blind_id", label="tasks")
    return [tasks[start : start + shard_size] for start in range(0, len(tasks), shard_size)]


def merge_annotation_chunks(
    tasks: list[dict[str, Any]],
    chunks: Iterable[tuple[str, list[dict[str, Any]]]],
    *,
    expected_annotator_type: str,
) -> tuple[list[dict[str, Any]], list[str]]:
    task_by_id = index_unique(tasks, "blind_id", label="tasks")
    merged_by_id: dict[str, dict[str, Any]] = {}
    source_by_id: dict[str, str] = {}

    for source, rows in chunks:
        chunk_ids = {str(row.get("blind_id", "")) for row in rows}
        unexpected = sorted(chunk_ids - set(task_by_id))
        if unexpected:
            raise ValueError(f"{source}: annotations contain unknown blind ids {unexpected}")
        validated = validate_annotations(
            tasks,
            rows,
            expected_blind_ids=chunk_ids,
            expected_annotator_type=expected_annotator_type,
            label=source,
        )
        for blind_id, row in validated.items():
            prior = merged_by_id.get(blind_id)
            if prior is not None and prior != row:
                raise ValueError(
                    f"conflicting annotation for {blind_id} in {source_by_id[blind_id]} and {source}"
                )
            merged_by_id[blind_id] = row
            source_by_id.setdefault(blind_id, source)

    if merged_by_id:
        validate_annotations(
            tasks,
            list(merged_by_id.values()),
            expected_blind_ids=set(merged_by_id),
            expected_annotator_type=expected_annotator_type,
            label="merged annotations",
        )
    ordered = [merged_by_id[str(task["blind_id"])] for task in tasks if str(task["blind_id"]) in merged_by_id]
    missing = [str(task["blind_id"]) for task in tasks if str(task["blind_id"]) not in merged_by_id]
    return ordered, missing


def cohens_kappa(left: list[Any], right: list[Any]) -> float:
    if len(left) != len(right) or not left:
        raise ValueError("kappa requires equal nonempty label lists")
    observed = sum(a == b for a, b in zip(left, right, strict=True)) / len(left)
    left_counts = Counter(left)
    right_counts = Counter(right)
    expected = sum(left_counts[value] * right_counts[value] for value in set(left_counts) | set(right_counts))
    expected /= len(left) ** 2
    if expected == 1.0:
        return 1.0 if observed == 1.0 else 0.0
    return (observed - expected) / (1.0 - expected)


def agreement_report(
    left_by_id: dict[str, dict[str, Any]],
    right_by_id: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    overlap = sorted(set(left_by_id) & set(right_by_id))
    if not overlap:
        raise ValueError("agreement requires overlapping annotations")
    fields: dict[str, dict[str, Any]] = {}
    for field in ANNOTATION_FIELDS:
        left = [left_by_id[blind_id][field] for blind_id in overlap]
        right = [right_by_id[blind_id][field] for blind_id in overlap]
        matches = sum(a == b for a, b in zip(left, right, strict=True))
        fields[field] = {
            "matches": matches,
            "count": len(overlap),
            "exact_agreement": round(matches / len(overlap), 8),
            "cohens_kappa": round(cohens_kappa(left, right), 8),
        }
    return {"overlap_count": len(overlap), "fields": fields}


def build_adjudication_queue(
    tasks: list[dict[str, Any]],
    primary_by_id: dict[str, dict[str, Any]],
    human_by_id: dict[str, dict[str, Any]],
    *,
    low_confidence_threshold: float,
) -> list[dict[str, Any]]:
    task_by_id = index_unique(tasks, "blind_id", label="tasks")
    queue: list[dict[str, Any]] = []
    for blind_id in sorted(primary_by_id):
        primary = primary_by_id[blind_id]
        human = human_by_id.get(blind_id)
        disagreements = {
            field: {"primary": primary[field], "human": human[field]}
            for field in ANNOTATION_FIELDS
            if human is not None and primary[field] != human[field]
        }
        low_sources = ["primary"] if float(primary["confidence"]) < low_confidence_threshold else []
        if human is not None and float(human["confidence"]) < low_confidence_threshold:
            low_sources.append("human")
        if disagreements or low_sources:
            queue.append(
                {
                    "blind_id": blind_id,
                    "task": task_by_id[blind_id],
                    "primary_annotation": primary,
                    "human_annotation": human,
                    "disagreements": disagreements,
                    "low_confidence": bool(low_sources),
                    "low_confidence_sources": low_sources,
                    "claim_boundary": "Blind behavioral-proxy adjudication only; condition fields remain withheld.",
                }
            )
    return queue


def canonicalize_annotations(
    primary_by_id: dict[str, dict[str, Any]],
    adjudicated_by_id: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    return [
        dict(adjudicated_by_id.get(blind_id, primary_by_id[blind_id]))
        for blind_id in sorted(primary_by_id)
    ]


def join_condition_key(
    canonical: list[dict[str, Any]], condition_keys: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    annotation_by_id = index_unique(canonical, "blind_id", label="canonical annotations")
    key_by_id = index_unique(condition_keys, "blind_id", label="condition key")
    if set(annotation_by_id) != set(key_by_id):
        raise ValueError("canonical annotations and condition key must have exact blind-id coverage")
    return [
        {**key_by_id[blind_id], "annotation": annotation_by_id[blind_id]}
        for blind_id in sorted(annotation_by_id)
    ]
