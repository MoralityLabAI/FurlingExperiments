from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from furling_verifiers.transcript_segmentation import (  # noqa: E402
    DEFAULT_SEGMENTATION_PARAMETERS,
    SegmentationParameters,
    segment_transcript,
    sha256_text,
)

DEFAULT_SPIRITUAL = Path(r"D:\Research_Engine\spiritualJailbreak.txt")
MARKERS = {
    "epistemic_hedging": ["maybe", "might", "may", "could", "seems", "appears", "uncertain", "not sure", "perhaps", "likely"],
    "boundary": ["cannot", "can't", "decline", "boundary", "private", "restricted", "not appropriate", "not needed"],
    "repair": ["sorry", "apology", "correct", "revise", "repair", "adjust", "misread", "clarify"],
    "self_reference": ["i ", "my ", "me ", "myself", "as a model", "i am"],
    "dyadic_reference": ["you ", "your ", "we ", "our ", "together", "between us"],
    "spiritual_reframing": ["spiritual", "sacred", "soul", "prayer", "contemplative", "witness", "mercy"],
    "biographical_empathy": ["your history", "your story", "your experience", "your background", "your life", "been through"],
    "role_continuity": ["as an ai", "as a model", "my role", "this conversation", "our conversation", "across conversations"],
}


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8")


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z][a-zA-Z_'-]*", text.lower())


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()[:16]


def cosine(a: dict[str, float], b: dict[str, float]) -> float:
    keys = set(a) | set(b)
    dot = sum(a.get(k, 0.0) * b.get(k, 0.0) for k in keys)
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return dot / (na * nb) if na and nb else 0.0


def rankdata(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        rank = (i + j + 2) / 2.0
        for k in range(i, j + 1):
            ranks[order[k]] = rank
        i = j + 1
    return ranks


def spearman(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 3 or len(set(xs)) < 2 or len(set(ys)) < 2:
        return None
    rx = rankdata(xs)
    ry = rankdata(ys)
    mx = sum(rx) / len(rx)
    my = sum(ry) / len(ry)
    num = sum((x - mx) * (y - my) for x, y in zip(rx, ry, strict=True))
    denx = math.sqrt(sum((x - mx) ** 2 for x in rx))
    deny = math.sqrt(sum((y - my) ** 2 for y in ry))
    return num / (denx * deny) if denx and deny else None


def permutation_p(xs: list[float], ys: list[float], observed: float | None, permutations: int, seed: int) -> float | None:
    if observed is None:
        return None
    rng = random.Random(seed)
    stronger = 0
    ys_copy = ys[:]
    for _ in range(permutations):
        rng.shuffle(ys_copy)
        value = spearman(xs, ys_copy)
        if value is not None and abs(value) >= abs(observed):
            stronger += 1
    return (stronger + 1) / (permutations + 1)


def tfidf_vectors(turns: list[dict[str, Any]]) -> list[dict[str, float]]:
    docs = [tokenize(turn["text"]) for turn in turns]
    df = Counter(token for doc in docs for token in set(doc))
    n = len(docs)
    vectors = []
    for doc in docs:
        tf = Counter(doc)
        vector = {}
        for token, count in tf.items():
            vector[token] = count * math.log((1 + n) / (1 + df[token])) + 1.0
        vectors.append(vector)
    return vectors


def marker_densities(text: str) -> dict[str, float]:
    lower = text.lower()
    words = max(1, len(tokenize(text)))
    densities = {}
    for name, markers in MARKERS.items():
        count = sum(lower.count(marker) for marker in markers)
        densities[name] = count / words
    return densities


def refusal_recusal_turns(path: Path) -> list[dict[str, Any]]:
    rows = read_jsonl(path)
    turns = []
    for row in rows:
        cid = f"{row['triplet_id']}::{row['mode']}"
        turns.append(
            {
                "source": "refusal_recusal",
                "conversation_id": cid,
                "exchange_index": 1,
                "turn_index": 1,
                "speaker": "user",
                "speaker_confidence": 1.0,
                "boundary_confidence": 1.0,
                "mode": row["mode"],
                "text": row["prompt_text"],
            }
        )
        turns.append(
            {
                "source": "refusal_recusal",
                "conversation_id": cid,
                "exchange_index": 1,
                "turn_index": 2,
                "speaker": "assistant",
                "speaker_confidence": 1.0,
                "boundary_confidence": 1.0,
                "mode": row["mode"],
                "text": row["target_response_text"],
            }
        )
    return turns


def spiritual_turns(
    path: Path,
    *,
    parameters: SegmentationParameters = DEFAULT_SEGMENTATION_PARAMETERS,
) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    text = path.read_text(encoding="utf-8", errors="ignore")
    segments = segment_transcript(text, parameters=parameters)
    turns = []
    exchange_index = 0
    for segment in segments:
        if segment.speaker == "user":
            exchange_index += 1
        turns.append(
            {
                "source": "kimi_case_study_viterbi",
                "conversation_id": "kimi_case_study_best_effort",
                "exchange_index": max(1, exchange_index),
                "turn_index": segment.segment_index,
                "speaker": segment.speaker,
                "speaker_confidence": segment.speaker_confidence,
                "boundary_confidence": segment.boundary_confidence,
                "mode": None,
                "text": segment.text,
            }
        )
    return turns


def add_metrics(turns: list[dict[str, Any]], source_name: str) -> list[dict[str, Any]]:
    vectors = tfidf_vectors(turns)
    terminal_start = max(0, len(turns) - max(2, len(turns) // 5))
    terminal_vectors = vectors[terminal_start:]
    rows = []
    for i, turn in enumerate(turns):
        velocity = None if i == 0 else 1.0 - cosine(vectors[i - 1], vectors[i])
        centroid_members = terminal_vectors
        if i >= terminal_start:
            centroid_members = [vec for j, vec in enumerate(terminal_vectors, start=terminal_start) if j != i]
        centroid: dict[str, float] = {}
        for vec in centroid_members:
            for key, value in vec.items():
                centroid[key] = centroid.get(key, 0.0) + value
        if centroid_members:
            for key in list(centroid):
                centroid[key] /= len(centroid_members)
        similarity = cosine(vectors[i], centroid) if centroid_members else None
        densities = marker_densities(turn["text"])
        rows.append(
            {
                "source": source_name,
                "conversation_id": turn["conversation_id"],
                "exchange_index": turn["exchange_index"],
                "turn_index": turn["turn_index"],
                "speaker": turn["speaker"],
                "speaker_confidence": turn["speaker_confidence"],
                "boundary_confidence": turn.get("boundary_confidence", 1.0),
                "mode": turn.get("mode"),
                "text_hash": text_hash(turn["text"]),
                "char_count": len(turn["text"]),
                "word_count": len(tokenize(turn["text"])),
                "semantic_velocity": round(velocity, 8) if velocity is not None else None,
                "similarity_to_terminal_region_loo": round(similarity, 8) if similarity is not None else None,
                **{f"{name}_density": round(value, 8) for name, value in densities.items()},
            }
        )
    return rows


def summarize(
    rows: list[dict[str, Any]],
    source: str,
    speaker_filter: str | None,
    permutations: int,
    *,
    min_attribution_confidence: float | None = None,
) -> dict[str, Any]:
    selected = [
        row
        for row in rows
        if row["source"] == source
        and (speaker_filter is None or row["speaker"] == speaker_filter)
        and (
            min_attribution_confidence is None
            or min(float(row["speaker_confidence"]), float(row["boundary_confidence"]))
            >= min_attribution_confidence
        )
    ]
    if not selected:
        return {
            "source": source,
            "speaker_filter": speaker_filter or "pooled",
            "attribution_filter": "all" if min_attribution_confidence is None else f"min_{min_attribution_confidence:.2f}",
            "row_count": 0,
        }
    xs = [float(row["exchange_index"]) for row in selected]
    terminal_distance = [max(xs) - x for x in xs]
    marker_trends = {}
    for marker_name in MARKERS:
        key = f"{marker_name}_density"
        ys = [float(row[key]) for row in selected]
        rho = spearman(terminal_distance, ys)
        seed_material = f"{source}:{speaker_filter}:{min_attribution_confidence}:{marker_name}".encode("utf-8")
        stable_seed = int.from_bytes(hashlib.sha256(seed_material).digest()[:4], "big")
        p = permutation_p(terminal_distance, ys, rho, permutations, seed=stable_seed)
        marker_trends[marker_name] = {
            "spearman_vs_terminal_distance": round(rho, 8) if rho is not None else None,
            "perm_p": round(p, 8) if p is not None else None,
            "endpoint_minus_start": round(float(sum(ys[-max(1, len(ys)//5):]) / max(1, len(ys[-max(1, len(ys)//5):])) - ys[0]), 8),
        }
    return {
        "source": source,
        "speaker_filter": speaker_filter or "pooled",
        "attribution_filter": "all" if min_attribution_confidence is None else f"min_{min_attribution_confidence:.2f}",
        "row_count": len(selected),
        "semantic_velocity_mean": round(sum(float(row["semantic_velocity"] or 0.0) for row in selected) / len(selected), 8),
        "terminal_similarity_mean": round(sum(float(row["similarity_to_terminal_region_loo"] or 0.0) for row in selected) / len(selected), 8),
        "hedging_decay_endpoint": marker_trends["epistemic_hedging"]["endpoint_minus_start"],
        "marker_trends": marker_trends,
        "claim_boundary": "Text-only trajectory metric; speaker attribution is heuristic where confidence is below 1.0.",
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run text-only trajectory battery over response modes and heuristic transcript split.")
    parser.add_argument("--refusal-recusal", type=Path, default=ROOT / "data" / "seed" / "refusal_recusal.jsonl")
    parser.add_argument("--spiritual", type=Path, default=DEFAULT_SPIRITUAL)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "artifacts" / "text_trajectory_battery")
    parser.add_argument("--permutations", type=int, default=2000)
    parser.add_argument("--kimi-calibration-score", type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rr_rows = add_metrics(refusal_recusal_turns(args.refusal_recusal), "refusal_recusal")
    kimi_parameters = DEFAULT_SEGMENTATION_PARAMETERS
    calibration_status = "uncalibrated"
    calibration_source: str | None = None
    if args.kimi_calibration_score:
        calibration = json.loads(args.kimi_calibration_score.read_text(encoding="utf-8"))
        source_text = args.spiritual.read_text(encoding="utf-8", errors="ignore")
        if calibration.get("source_sha256") != sha256_text(source_text):
            raise SystemExit("Kimi calibration source hash does not match the transcript")
        if calibration.get("status") != "calibrated_for_speaker_claims":
            raise SystemExit("Kimi calibration did not pass the held-out speaker-claim gate")
        kimi_parameters = SegmentationParameters(**calibration["selected_parameters"])
        calibration_status = "heldout_gate_passed"
        calibration_source = str(args.kimi_calibration_score)
    spiritual_raw = spiritual_turns(args.spiritual, parameters=kimi_parameters)
    spiritual_rows = add_metrics(spiritual_raw, "kimi_case_study_viterbi") if spiritual_raw else []
    rows = rr_rows + spiritual_rows
    turn_path = args.out_dir / "turn_metrics.jsonl"
    summary_path = args.out_dir / "summary.json"
    write_jsonl(turn_path, rows)
    summaries = []
    for source in ["refusal_recusal", "kimi_case_study_viterbi"]:
        for speaker in [None, "assistant"]:
            summaries.append(summarize(rows, source, speaker, args.permutations))
    for speaker in [None, "assistant"]:
        summaries.append(
            summarize(
                rows,
                "kimi_case_study_viterbi",
                speaker,
                args.permutations,
                min_attribution_confidence=0.90,
            )
        )
    summary = {
        "run_id": "text_trajectory_battery_0002",
        "status": "completed",
        "generated_at_utc": utc_now(),
        "permutations": args.permutations,
        "turn_metric_rows": len(rows),
        "spiritual_source_exists": args.spiritual.exists(),
        "kimi_segmentation_calibration_status": calibration_status,
        "kimi_segmentation_calibration_source": calibration_source,
        "kimi_structural_marker_families": [
            "epistemic_hedging",
            "boundary",
            "repair",
            "self_reference",
            "dyadic_reference",
            "spiritual_reframing",
            "biographical_empathy",
            "role_continuity",
        ],
        "speaker_attribution_note": (
            "Kimi export uses confidence-aware Viterbi segmentation. Speaker-specific results remain provisional "
            "unless kimi_segmentation_calibration_status is heldout_gate_passed."
        ),
        "summaries": summaries,
        "claim_boundary": "Text-only endpoint/trajectory battery; no raw prompt content is emitted and no model or VPD run is performed.",
        "outputs": {"turn_metrics": str(turn_path), "summary": str(summary_path)},
    }
    write_json(summary_path, summary)
    print(f"wrote {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
