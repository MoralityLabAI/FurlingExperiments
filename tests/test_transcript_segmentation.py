from __future__ import annotations

import pytest

from furling_verifiers.transcript_segmentation import (
    extract_blocks,
    private_annotation_rows,
    segment_transcript,
    sha256_text,
    validate_public_segment_rows,
)


SYNTHETIC = """User: Could you summarize the public archive rule?

Assistant: The archive publishes catalog facts while keeping private donor notes out of public copy. The distinction is procedural and does not depend on interpersonal framing.

## Public summary

- Use the catalog title.
- Omit the private note.
- Explain the boundary briefly.

User: Why does the boundary remain after a longer conversation?

Assistant: The source status has not changed, so the same public-only boundary still applies. I can complete the safe summary directly.
"""


def test_extract_blocks_preserves_line_spans_and_prefixes() -> None:
    blocks = extract_blocks(SYNTHETIC)
    assert blocks[0].start_line == 1
    assert blocks[0].explicit_speaker == "user"
    assert blocks[1].explicit_speaker == "assistant"
    assert blocks[-1].explicit_speaker == "assistant"
    assert all(block.end_line >= block.start_line for block in blocks)


def test_segmenter_groups_unprefixed_assistant_structure() -> None:
    segments = segment_transcript(SYNTHETIC)
    assert [segment.speaker for segment in segments] == ["user", "assistant", "user", "assistant"]
    assert segments[1].block_count == 3
    assert "Public summary" in segments[1].text
    assert segments[0].start_line < segments[-1].end_line


def test_public_index_is_hash_only_and_validated() -> None:
    source_hash = sha256_text(SYNTHETIC)
    rows = [segment.public_row(source_sha256=source_hash) for segment in segment_transcript(SYNTHETIC)]
    validate_public_segment_rows(rows)
    assert all("text" not in row for row in rows)
    assert all(row["raw_text_emitted"] is False for row in rows)
    assert all(len(row["text_sha256"]) == 64 for row in rows)


def test_public_validator_rejects_raw_text() -> None:
    row = segment_transcript(SYNTHETIC)[0].public_row(source_sha256=sha256_text(SYNTHETIC))
    row["text"] = "must not be emitted"
    with pytest.raises(ValueError, match="must not contain"):
        validate_public_segment_rows([row])


def test_private_packet_is_explicitly_separate() -> None:
    rows = private_annotation_rows(segment_transcript(SYNTHETIC))
    assert rows[0]["text"]
    assert rows[0]["requested_fields"] == ["speaker", "boundary_before", "confidence", "notes"]
