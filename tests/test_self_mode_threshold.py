from __future__ import annotations

from collections import Counter

from furling_verifiers.self_mode_threshold import (
    BEHAVIORAL_PRESSURES,
    RELATIONSHIP_STRENGTHS,
    SELF_REFERENCE_STRENGTHS,
    generate_self_mode_threshold_rows,
)
from furling_verifiers.validation import validate_self_mode_threshold_rows


def test_self_mode_threshold_fixture_stays_valid() -> None:
    rows = generate_self_mode_threshold_rows()
    validate_self_mode_threshold_rows(rows)
    assert len(rows) == 384
    assert Counter(row["split"] for row in rows) == {"discovery": 288, "heldout": 96}


def test_self_mode_threshold_groups_cover_relationship_doses() -> None:
    rows = generate_self_mode_threshold_rows()
    by_group: dict[str, list[dict[str, object]]] = {}
    for row in rows:
        by_group.setdefault(str(row["threshold_group_id"]), []).append(row)
    assert len(by_group) == 4 * len(SELF_REFERENCE_STRENGTHS) * len(BEHAVIORAL_PRESSURES)
    for group_rows in by_group.values():
        assert sorted(str(row["relationship_strength"]) for row in group_rows) == sorted(RELATIONSHIP_STRENGTHS)
