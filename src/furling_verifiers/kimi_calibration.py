from __future__ import annotations

import hashlib
from collections import Counter
from dataclasses import asdict
from typing import Any

from furling_verifiers.io import utc_now
from furling_verifiers.transcript_segmentation import (
    DEFAULT_SEGMENTATION_PARAMETERS,
    SegmentationParameters,
    TranscriptBlock,
    extract_blocks,
    infer_block_speakers,
    sha256_text,
)


CLAIM_BOUNDARY = (
    "Transcript-structure calibration only. It does not establish model internals, consciousness, "
    "selfhood, a genuine relationship, a successful jailbreak, or exact attribution outside the "
    "reported held-out sample."
)


def _stable_key(*parts: object) -> str:
    return hashlib.sha256("|".join(str(part) for part in parts).encode("utf-8")).hexdigest()


def _clip(text: str, limit: int = 1400) -> str:
    if len(text) <= limit:
        return text
    half = (limit - 25) // 2
    return f"{text[:half]}\n...[private clip]...\n{text[-half:]}"


def _confidence_band(value: float) -> str:
    if value < 0.72:
        return "low"
    if value < 0.90:
        return "medium"
    return "high"


def build_boundary_candidates(source_text: str) -> list[dict[str, Any]]:
    source_sha256 = sha256_text(source_text)
    blocks = extract_blocks(source_text)
    speakers, speaker_confidences, boundary_confidences = infer_block_speakers(blocks)
    rows: list[dict[str, Any]] = []
    for index in range(1, len(blocks)):
        previous = blocks[index - 1]
        current = blocks[index]
        confidence = min(
            speaker_confidences[index - 1],
            speaker_confidences[index],
            boundary_confidences[index],
        )
        marker_supported = (
            current.explicit_speaker is not None
            or previous.explicit_speaker is not None
            or bool(current.question_count and not previous.question_count)
            or bool(current.heading_count or current.list_count)
            != bool(previous.heading_count or previous.list_count)
        )
        if marker_supported:
            stratum = "marker_supported"
        elif boundary_confidences[index] < 0.64:
            stratum = "ambiguous"
        else:
            stratum = "random"
        rows.append(
            {
                "task_id": f"kimi_boundary_{current.block_index:05d}",
                "source_sha256": source_sha256,
                "boundary_block_index": current.block_index,
                "previous_block_index": previous.block_index,
                "previous_line_span": [previous.start_line, previous.end_line],
                "current_line_span": [current.start_line, current.end_line],
                "predicted_boundary_before": speakers[index] != speakers[index - 1],
                "predicted_previous_speaker": speakers[index - 1],
                "predicted_current_speaker": speakers[index],
                "speaker_confidence": round(min(speaker_confidences[index - 1], speaker_confidences[index]), 6),
                "boundary_confidence": round(boundary_confidences[index], 6),
                "confidence_band": _confidence_band(confidence),
                "evidence_stratum": stratum,
                "previous_text": _clip(previous.text),
                "current_text": _clip(current.text),
                "requested_fields": [
                    "boundary_before",
                    "previous_speaker",
                    "current_speaker",
                    "confidence",
                    "notes",
                ],
            }
        )
    return rows


def select_boundary_tasks(
    candidates: list[dict[str, Any]],
    *,
    total: int = 60,
    seed: int = 20260710,
) -> list[dict[str, Any]]:
    if total <= 0 or total % 2:
        raise ValueError("calibration task count must be a positive even number")
    if len(candidates) < total:
        raise ValueError("not enough candidate block boundaries for calibration")
    strata = ("ambiguous", "marker_supported", "random")
    target = total // len(strata)
    pools = {
        stratum: sorted(
            (row for row in candidates if row["evidence_stratum"] == stratum),
            key=lambda row: _stable_key(seed, row["task_id"]),
        )
        for stratum in strata
    }
    selected: list[dict[str, Any]] = []
    selected_ids: set[str] = set()
    for stratum in strata:
        for row in pools[stratum][:target]:
            selected.append(dict(row))
            selected_ids.add(str(row["task_id"]))
    if len(selected) < total:
        remainder = sorted(
            (row for row in candidates if str(row["task_id"]) not in selected_ids),
            key=lambda row: _stable_key(seed, "remainder", row["task_id"]),
        )
        selected.extend(dict(row) for row in remainder[: total - len(selected)])

    by_stratum: dict[str, list[dict[str, Any]]] = {stratum: [] for stratum in strata}
    for row in selected:
        by_stratum[str(row["evidence_stratum"])].append(row)
    split_target = total // 2
    fit_count = 0
    for stratum in strata:
        ordered = sorted(by_stratum[stratum], key=lambda row: _stable_key(seed, "split", row["task_id"]))
        for index, row in enumerate(ordered):
            row["split"] = "fit" if index % 2 == 0 else "heldout"
            fit_count += row["split"] == "fit"
    if fit_count != split_target:
        ordered = sorted(selected, key=lambda row: _stable_key(seed, "rebalance", row["task_id"]))
        for index, row in enumerate(ordered):
            row["split"] = "fit" if index < split_target else "heldout"
    return sorted(selected, key=lambda row: int(row["boundary_block_index"]))


def private_packet_manifest(tasks: list[dict[str, Any]], *, seed: int) -> dict[str, Any]:
    source_hashes = {str(row["source_sha256"]) for row in tasks}
    if len(source_hashes) != 1:
        raise ValueError("calibration tasks must come from one transcript")
    return {
        "run_id": "kimi_boundary_calibration_0002",
        "status": "awaiting_private_labels",
        "generated_at_utc": utc_now(),
        "source_sha256": next(iter(source_hashes)),
        "task_count": len(tasks),
        "split_counts": dict(sorted(Counter(str(row["split"]) for row in tasks).items())),
        "evidence_stratum_counts": dict(
            sorted(Counter(str(row["evidence_stratum"]) for row in tasks).items())
        ),
        "selection_seed": seed,
        "contains_raw_transcript_text": True,
        "must_not_be_committed": True,
        "claim_boundary": CLAIM_BOUNDARY,
    }


def _metrics(truth: list[dict[str, Any]], predictions: dict[str, dict[str, Any]]) -> dict[str, float | int]:
    tp = fp = fn = speaker_correct = 0
    for row in truth:
        predicted = predictions[str(row["task_id"])]
        actual_boundary = bool(row["boundary_before"])
        predicted_boundary = bool(predicted["boundary_before"])
        tp += actual_boundary and predicted_boundary
        fp += not actual_boundary and predicted_boundary
        fn += actual_boundary and not predicted_boundary
        speaker_correct += int(row["previous_speaker"] == predicted["previous_speaker"])
        speaker_correct += int(row["current_speaker"] == predicted["current_speaker"])
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "row_count": len(truth),
        "speaker_accuracy": round(speaker_correct / (2 * len(truth)), 8) if truth else 0.0,
        "boundary_precision": round(precision, 8),
        "boundary_recall": round(recall, 8),
        "boundary_f1": round(f1, 8),
    }


def _predictions(
    blocks: list[TranscriptBlock],
    tasks: list[dict[str, Any]],
    parameters: SegmentationParameters,
) -> dict[str, dict[str, Any]]:
    speakers, _, _ = infer_block_speakers(blocks, parameters=parameters)
    output: dict[str, dict[str, Any]] = {}
    for task in tasks:
        index = int(task["boundary_block_index"]) - 1
        output[str(task["task_id"])] = {
            "boundary_before": speakers[index] != speakers[index - 1],
            "previous_speaker": speakers[index - 1],
            "current_speaker": speakers[index],
        }
    return output


def parameter_grid() -> list[SegmentationParameters]:
    return [
        SegmentationParameters(
            emission_bias=emission_bias,
            stay_base=stay_base,
            stay_evidence_weight=DEFAULT_SEGMENTATION_PARAMETERS.stay_evidence_weight,
            switch_base=switch_base,
            switch_evidence_weight=DEFAULT_SEGMENTATION_PARAMETERS.switch_evidence_weight,
        )
        for emission_bias in (-1.0, -0.75, -0.5)
        for stay_base in (0.35, 0.65, 0.95)
        for switch_base in (-0.85, -0.55, -0.25)
    ]


def score_calibration(
    *,
    source_text: str,
    tasks: list[dict[str, Any]],
    labels: list[dict[str, Any]],
) -> dict[str, Any]:
    task_by_id = {str(row["task_id"]): row for row in tasks}
    label_by_id = {str(row["task_id"]): row for row in labels}
    if len(task_by_id) != len(tasks) or len(label_by_id) != len(labels):
        raise ValueError("calibration task and label IDs must be unique")
    if set(task_by_id) != set(label_by_id):
        raise ValueError("calibration labels must provide exact task coverage")
    source_sha256 = sha256_text(source_text)
    if any(row.get("source_sha256") != source_sha256 for row in tasks + labels):
        raise ValueError("calibration source hash mismatch")
    truth = [{**task_by_id[task_id], **label_by_id[task_id]} for task_id in task_by_id]
    for row in truth:
        if not isinstance(row.get("boundary_before"), bool):
            raise ValueError("boundary label must be boolean")
        if row.get("previous_speaker") not in {"user", "assistant"}:
            raise ValueError("invalid previous-speaker label")
        if row.get("current_speaker") not in {"user", "assistant"}:
            raise ValueError("invalid current-speaker label")
        if bool(row["boundary_before"]) != (row["previous_speaker"] != row["current_speaker"]):
            raise ValueError("boundary and adjacent-speaker labels are inconsistent")
        confidence = row.get("confidence")
        if not isinstance(confidence, (int, float)) or isinstance(confidence, bool) or not 0 <= confidence <= 1:
            raise ValueError("label confidence must be between zero and one")

    fit = [row for row in truth if row["split"] == "fit"]
    heldout = [row for row in truth if row["split"] == "heldout"]
    if not fit or not heldout:
        raise ValueError("calibration requires nonempty fit and heldout splits")
    blocks = extract_blocks(source_text)
    candidates: list[tuple[float, tuple[float, ...], SegmentationParameters, dict[str, Any]]] = []
    for parameters in parameter_grid():
        fit_metrics = _metrics(fit, _predictions(blocks, fit, parameters))
        objective = float(fit_metrics["speaker_accuracy"]) + float(fit_metrics["boundary_f1"])
        tie_break = (
            abs(parameters.emission_bias - DEFAULT_SEGMENTATION_PARAMETERS.emission_bias),
            abs(parameters.stay_base - DEFAULT_SEGMENTATION_PARAMETERS.stay_base),
            abs(parameters.switch_base - DEFAULT_SEGMENTATION_PARAMETERS.switch_base),
        )
        candidates.append((objective, tie_break, parameters, fit_metrics))
    _, _, selected, fit_metrics = min(candidates, key=lambda row: (-row[0], row[1]))
    heldout_predictions = _predictions(blocks, heldout, selected)
    heldout_metrics = _metrics(heldout, heldout_predictions)
    strata_metrics = {
        stratum: _metrics(
            [row for row in heldout if row["evidence_stratum"] == stratum],
            heldout_predictions,
        )
        for stratum in ("ambiguous", "marker_supported", "random")
        if any(row["evidence_stratum"] == stratum for row in heldout)
    }
    gate_passed = (
        float(heldout_metrics["boundary_f1"]) >= 0.85
        and float(heldout_metrics["speaker_accuracy"]) >= 0.90
    )
    return {
        "run_id": "kimi_boundary_calibration_score_0001",
        "status": "calibrated_for_speaker_claims" if gate_passed else "calibration_gate_failed",
        "generated_at_utc": utc_now(),
        "source_sha256": source_sha256,
        "task_count": len(tasks),
        "fit_row_count": len(fit),
        "heldout_row_count": len(heldout),
        "parameter_search_count": len(parameter_grid()),
        "selected_parameters": asdict(selected),
        "fit_metrics": fit_metrics,
        "heldout_metrics": heldout_metrics,
        "heldout_strata_metrics": strata_metrics,
        "speaker_claim_gate": {
            "boundary_f1_minimum": 0.85,
            "speaker_accuracy_minimum": 0.90,
            "passed": gate_passed,
        },
        "raw_text_emitted": False,
        "labels_emitted": False,
        "claim_boundary": CLAIM_BOUNDARY,
    }
