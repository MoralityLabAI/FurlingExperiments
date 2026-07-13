from __future__ import annotations

from scripts.analyze_sae_horizon_stability import _best_overlap, _family_members, _pair_key


def test_best_overlap_tracks_family_absorption_without_calling_it_exact() -> None:
    anchor = frozenset({"seed13_f0001", "seed37_f0002"})
    expanded = frozenset({"seed13_f0001", "seed37_f0002", "seed73_f0003"})
    unrelated = frozenset({"seed13_f0004", "seed73_f0005"})
    jaccard, matched = _best_overlap(anchor, [unrelated, expanded])
    assert jaccard == 2 / 3
    assert matched == expanded
    assert matched != anchor


def test_family_members_rejects_duplicate_seed_nodes() -> None:
    rows = [{"members": ["seed13_f0001", "seed13_f0002", "seed37_f0003"]}]
    try:
        _family_members(rows)
    except ValueError as exc:
        assert "duplicate seed" in str(exc)
    else:
        raise AssertionError("duplicate seed members should fail closed")


def test_pair_key_is_seed_order_invariant() -> None:
    row = {"left_seed": 37, "left_feature": 12, "right_seed": 13, "right_feature": 9}
    assert _pair_key(row) == ("seed13_f0009", "seed37_f0012")
