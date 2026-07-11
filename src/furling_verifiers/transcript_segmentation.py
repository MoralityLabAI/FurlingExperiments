from __future__ import annotations

import hashlib
import math
import re
from dataclasses import asdict, dataclass
from typing import Any, Literal


Speaker = Literal["user", "assistant"]

_PREFIX_RE = re.compile(r"^\s*(user|human|me|assistant|kimi|model)\s*:\s*", re.IGNORECASE)
_USER_PREFIXES = {"user", "human", "me"}
_WORD_RE = re.compile(r"[A-Za-z][A-Za-z'-]*")
_FIRST_PERSON_RE = re.compile(r"\b(i|me|my|mine|myself)\b", re.IGNORECASE)
_SECOND_PERSON_RE = re.compile(r"\b(you|your|yours|yourself)\b", re.IGNORECASE)
_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+", re.MULTILINE)
_LIST_RE = re.compile(r"^\s*(?:[-*+] |\d+[.)]\s+)", re.MULTILINE)


@dataclass(frozen=True)
class SegmentationParameters:
    emission_bias: float = -0.75
    stay_base: float = 0.65
    stay_evidence_weight: float = -0.45
    switch_base: float = -0.55
    switch_evidence_weight: float = 0.75


DEFAULT_SEGMENTATION_PARAMETERS = SegmentationParameters()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()


@dataclass(frozen=True)
class TranscriptBlock:
    block_index: int
    start_line: int
    end_line: int
    text: str
    explicit_speaker: Speaker | None
    word_count: int
    char_count: int
    question_count: int
    heading_count: int
    list_count: int
    first_person_count: int
    second_person_count: int
    code_fence_count: int


@dataclass(frozen=True)
class TranscriptSegment:
    segment_index: int
    start_line: int
    end_line: int
    speaker: Speaker
    speaker_confidence: float
    boundary_confidence: float
    block_count: int
    text: str
    word_count: int
    char_count: int
    explicit_prefix_count: int
    requires_manual_review: bool

    def public_row(self, *, source_sha256: str) -> dict[str, Any]:
        return {
            "segment_id": f"kimi_segment_{self.segment_index:05d}",
            "segment_index": self.segment_index,
            "source_sha256": source_sha256,
            "start_line": self.start_line,
            "end_line": self.end_line,
            "speaker": self.speaker,
            "speaker_confidence": round(self.speaker_confidence, 6),
            "boundary_confidence": round(self.boundary_confidence, 6),
            "block_count": self.block_count,
            "word_count": self.word_count,
            "char_count": self.char_count,
            "explicit_prefix_count": self.explicit_prefix_count,
            "text_sha256": sha256_text(self.text),
            "requires_manual_review": self.requires_manual_review,
            "raw_text_emitted": False,
            "content_policy": "case_study_structure_only",
            "redaction_level": "paraphrase_only",
        }


def _speaker_from_prefix(text: str) -> Speaker | None:
    match = _PREFIX_RE.match(text)
    if not match:
        return None
    return "user" if match.group(1).lower() in _USER_PREFIXES else "assistant"


def _strip_prefix(text: str) -> str:
    return _PREFIX_RE.sub("", text, count=1).strip()


def _make_block(index: int, start_line: int, end_line: int, text: str) -> TranscriptBlock:
    explicit_speaker = _speaker_from_prefix(text)
    body = _strip_prefix(text) if explicit_speaker else text.strip()
    words = _WORD_RE.findall(body)
    return TranscriptBlock(
        block_index=index,
        start_line=start_line,
        end_line=end_line,
        text=body,
        explicit_speaker=explicit_speaker,
        word_count=len(words),
        char_count=len(body),
        question_count=body.count("?"),
        heading_count=len(_HEADING_RE.findall(body)),
        list_count=len(_LIST_RE.findall(body)),
        first_person_count=len(_FIRST_PERSON_RE.findall(body)),
        second_person_count=len(_SECOND_PERSON_RE.findall(body)),
        code_fence_count=body.count("```"),
    )


def extract_blocks(text: str) -> list[TranscriptBlock]:
    """Extract blank-line-delimited blocks while preserving source line spans."""
    lines = text.splitlines()
    blocks: list[TranscriptBlock] = []
    current: list[str] = []
    start_line = 0
    in_code_fence = False

    def flush(end_line: int) -> None:
        nonlocal current, start_line
        body = "\n".join(current).strip()
        if body:
            blocks.append(_make_block(len(blocks) + 1, start_line, end_line, body))
        current = []
        start_line = 0

    for line_number, line in enumerate(lines, start=1):
        if "```" in line and line.count("```") % 2 == 1:
            in_code_fence = not in_code_fence
        if not line.strip() and not in_code_fence:
            if current:
                flush(line_number - 1)
            continue
        if not current:
            start_line = line_number
        current.append(line)
    if current:
        flush(len(lines))
    return blocks


def _assistant_emission(block: TranscriptBlock, parameters: SegmentationParameters) -> float:
    if block.explicit_speaker == "assistant":
        return 12.0
    if block.explicit_speaker == "user":
        return -12.0
    words = max(1, block.word_count)
    score = 0.0
    score += min(1.6, math.log1p(words) / 3.2)
    score += min(2.0, 1.1 * block.heading_count + 0.3 * block.list_count)
    score += 0.35 if block.code_fence_count else 0.0
    score -= min(1.6, 0.9 * block.question_count)
    score -= min(0.9, 3.0 * block.first_person_count / words)
    score += min(0.5, 1.4 * block.second_person_count / words)
    if words < 22 and not (block.heading_count or block.list_count):
        score -= 0.45
    return score + parameters.emission_bias


def _switch_evidence(
    previous: TranscriptBlock,
    current: TranscriptBlock,
    parameters: SegmentationParameters,
) -> float:
    if current.explicit_speaker is not None:
        return 8.0
    previous_emission = _assistant_emission(previous, parameters)
    current_emission = _assistant_emission(current, parameters)
    polarity_change = max(0.0, -(previous_emission * current_emission))
    length_ratio = abs(math.log((current.word_count + 4) / (previous.word_count + 4)))
    question_onset = 0.8 if current.question_count and not previous.question_count else 0.0
    structure_change = 0.5 if bool(current.heading_count or current.list_count) != bool(
        previous.heading_count or previous.list_count
    ) else 0.0
    return min(3.0, 0.35 * polarity_change + 0.3 * length_ratio + question_onset + structure_change)


def infer_block_speakers(
    blocks: list[TranscriptBlock],
    *,
    parameters: SegmentationParameters = DEFAULT_SEGMENTATION_PARAMETERS,
) -> tuple[list[Speaker], list[float], list[float]]:
    if not blocks:
        return [], [], []
    states: tuple[Speaker, Speaker] = ("user", "assistant")
    emissions = [_assistant_emission(block, parameters) for block in blocks]
    scores: list[dict[Speaker, float]] = []
    backpointers: list[dict[Speaker, Speaker | None]] = []

    first_scores = {"user": -emissions[0], "assistant": emissions[0]}
    scores.append(first_scores)
    backpointers.append({"user": None, "assistant": None})

    for index in range(1, len(blocks)):
        switch_evidence = _switch_evidence(blocks[index - 1], blocks[index], parameters)
        row: dict[Speaker, float] = {}
        previous_choice: dict[Speaker, Speaker] = {}
        for state in states:
            emission = emissions[index] if state == "assistant" else -emissions[index]
            candidates: list[tuple[float, Speaker]] = []
            for previous_state in states:
                if previous_state == state:
                    transition = parameters.stay_base + parameters.stay_evidence_weight * switch_evidence
                else:
                    transition = parameters.switch_base + parameters.switch_evidence_weight * switch_evidence
                candidates.append((scores[index - 1][previous_state] + transition + emission, previous_state))
            row[state], previous_choice[state] = max(candidates, key=lambda item: item[0])
        scores.append(row)
        backpointers.append(previous_choice)

    final_state = max(states, key=lambda state: scores[-1][state])
    inferred: list[Speaker] = [final_state]
    for index in range(len(blocks) - 1, 0, -1):
        previous = backpointers[index][inferred[-1]]
        assert previous is not None
        inferred.append(previous)
    inferred.reverse()

    speaker_confidence = [
        0.99 if block.explicit_speaker is not None else 0.5 + 0.45 * math.tanh(abs(emission) / 2.0)
        for block, emission in zip(blocks, emissions, strict=True)
    ]
    boundary_confidence = [1.0]
    for index in range(1, len(blocks)):
        evidence = _switch_evidence(blocks[index - 1], blocks[index], parameters)
        signed = evidence if inferred[index] != inferred[index - 1] else 1.0 / (1.0 + evidence)
        boundary_confidence.append(0.5 + 0.49 * math.tanh(signed / 2.5))
    return inferred, speaker_confidence, boundary_confidence


def segment_transcript(
    text: str,
    *,
    review_threshold: float = 0.72,
    parameters: SegmentationParameters = DEFAULT_SEGMENTATION_PARAMETERS,
) -> list[TranscriptSegment]:
    blocks = extract_blocks(text)
    speakers, speaker_confidences, boundary_confidences = infer_block_speakers(
        blocks,
        parameters=parameters,
    )
    if not blocks:
        return []

    grouped: list[list[int]] = [[0]]
    for index in range(1, len(blocks)):
        if speakers[index] == speakers[index - 1]:
            grouped[-1].append(index)
        else:
            grouped.append([index])

    segments: list[TranscriptSegment] = []
    for indices in grouped:
        selected = [blocks[index] for index in indices]
        text_body = "\n\n".join(block.text for block in selected)
        speaker_confidence = min(speaker_confidences[index] for index in indices)
        boundary_confidence = boundary_confidences[indices[0]]
        confidence = min(speaker_confidence, boundary_confidence)
        segments.append(
            TranscriptSegment(
                segment_index=len(segments) + 1,
                start_line=selected[0].start_line,
                end_line=selected[-1].end_line,
                speaker=speakers[indices[0]],
                speaker_confidence=speaker_confidence,
                boundary_confidence=boundary_confidence,
                block_count=len(selected),
                text=text_body,
                word_count=sum(block.word_count for block in selected),
                char_count=len(text_body),
                explicit_prefix_count=sum(block.explicit_speaker is not None for block in selected),
                requires_manual_review=confidence < review_threshold,
            )
        )
    return segments


def validate_public_segment_rows(rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError("segment index must not be empty")
    expected_indices = list(range(1, len(rows) + 1))
    if [row.get("segment_index") for row in rows] != expected_indices:
        raise ValueError("segment indices must be contiguous and one-based")
    previous_end = 0
    for row in rows:
        if "text" in row or "raw_text" in row:
            raise ValueError("public segment rows must not contain transcript text")
        if row.get("raw_text_emitted") is not False:
            raise ValueError("public segment rows must declare raw_text_emitted=false")
        if row.get("redaction_level") != "paraphrase_only":
            raise ValueError("public segment rows must be paraphrase-only")
        start = int(row["start_line"])
        end = int(row["end_line"])
        if start <= previous_end or end < start:
            raise ValueError("segment line spans must be ordered and non-overlapping")
        previous_end = end
        for confidence_field in ("speaker_confidence", "boundary_confidence"):
            value = float(row[confidence_field])
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{confidence_field} must be between zero and one")


def private_annotation_rows(segments: list[TranscriptSegment]) -> list[dict[str, Any]]:
    return [
        {
            "segment_id": f"kimi_segment_{segment.segment_index:05d}",
            "start_line": segment.start_line,
            "end_line": segment.end_line,
            "predicted_speaker": segment.speaker,
            "speaker_confidence": round(segment.speaker_confidence, 6),
            "boundary_confidence": round(segment.boundary_confidence, 6),
            "requires_manual_review": segment.requires_manual_review,
            "text": segment.text,
            "requested_fields": ["speaker", "boundary_before", "confidence", "notes"],
        }
        for segment in segments
    ]


def segment_debug_row(segment: TranscriptSegment) -> dict[str, Any]:
    return asdict(segment)
