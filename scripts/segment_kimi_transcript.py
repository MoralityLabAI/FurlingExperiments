from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from furling_verifiers.io import read_json, write_json, write_jsonl  # noqa: E402
from furling_verifiers.transcript_segmentation import (  # noqa: E402
    DEFAULT_SEGMENTATION_PARAMETERS,
    SegmentationParameters,
    TranscriptSegment,
    segment_transcript,
    sha256_text,
    validate_public_segment_rows,
)


DEFAULT_SOURCE = Path(r"D:\Research_Engine\spiritualJailbreak.txt")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a confidence-aware, hash-only index of the Kimi case-study transcript.")
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "artifacts" / "kimi_transcript_resegmentation")
    parser.add_argument("--review-threshold", type=float, default=0.72)
    parser.add_argument("--calibration-score", type=Path)
    return parser.parse_args()


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _confidence_band(segment: TranscriptSegment) -> str:
    confidence = min(segment.speaker_confidence, segment.boundary_confidence)
    if confidence < 0.72:
        return "low"
    if confidence < 0.90:
        return "medium"
    return "high"


def main() -> int:
    args = parse_args()
    if not 0.5 <= args.review_threshold <= 1.0:
        raise SystemExit("--review-threshold must be between 0.5 and 1.0")
    if not args.source.exists():
        raise SystemExit(f"transcript source does not exist: {args.source}")

    source_text = args.source.read_text(encoding="utf-8", errors="ignore")
    source_sha256 = sha256_text(source_text)
    parameters = DEFAULT_SEGMENTATION_PARAMETERS
    calibration_applied = False
    if args.calibration_score:
        calibration = read_json(args.calibration_score)
        if calibration.get("source_sha256") != source_sha256:
            raise SystemExit("calibration report source hash does not match the transcript")
        if calibration.get("status") != "calibrated_for_speaker_claims":
            raise SystemExit("calibration report did not pass the held-out speaker-claim gate")
        parameters = SegmentationParameters(**calibration["selected_parameters"])
        calibration_applied = True
    segments = segment_transcript(
        source_text,
        review_threshold=args.review_threshold,
        parameters=parameters,
    )
    public_rows = [segment.public_row(source_sha256=source_sha256) for segment in segments]
    validate_public_segment_rows(public_rows)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    index_path = args.out_dir / "segment_index.jsonl"
    summary_path = args.out_dir / "summary.json"
    write_jsonl(index_path, public_rows)

    confidence_bands = Counter(_confidence_band(segment) for segment in segments)
    speaker_counts = Counter(segment.speaker for segment in segments)
    calibration_manifest_path = args.out_dir / "calibration_packet_manifest.json"
    calibration_manifest = read_json(calibration_manifest_path) if calibration_manifest_path.exists() else None

    summary: dict[str, Any] = {
        "run_id": "kimi_transcript_resegmentation_0001",
        "status": "calibrated" if calibration_applied else "needs_manual_calibration",
        "generated_at_utc": utc_now(),
        "source_name": args.source.name,
        "source_sha256": source_sha256,
        "source_line_count": len(source_text.splitlines()),
        "segment_count": len(segments),
        "speaker_counts": dict(sorted(speaker_counts.items())),
        "confidence_band_counts": {band: confidence_bands.get(band, 0) for band in ("low", "medium", "high")},
        "manual_review_count": sum(segment.requires_manual_review for segment in segments),
        "calibration_task_count": int(calibration_manifest.get("task_count", 0)) if calibration_manifest else 0,
        "calibration_applied": calibration_applied,
        "segmentation_parameters": {
            "emission_bias": parameters.emission_bias,
            "stay_base": parameters.stay_base,
            "stay_evidence_weight": parameters.stay_evidence_weight,
            "switch_base": parameters.switch_base,
            "switch_evidence_weight": parameters.switch_evidence_weight,
        },
        "private_packet_emitted": bool(calibration_manifest and calibration_manifest.get("private_packet_emitted")),
        "segmentation_method": "paragraph features with explicit-prefix constraints and soft-transition Viterbi decoding",
        "attribution_uncertainty": (
            "Speaker and boundary labels are model-free heuristic predictions until the private calibration packet is labeled. "
            "Inferential use must include high-confidence-only sensitivity analysis."
        ),
        "claim_boundary": (
            "Hash-only transcript structure index. No raw Kimi text, operational prompt content, model run, "
            "or consciousness claim is emitted."
        ),
        "outputs": {"segment_index": str(index_path), "summary": str(summary_path)},
    }
    write_json(summary_path, summary)
    print(json.dumps({"summary": str(summary_path), "segments": len(segments), "status": summary["status"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
