from __future__ import annotations

from furling_verifiers.sae import _auto_audit, _split_metrics, _triplet_centered_metrics


def _rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for split, triplets in [("discovery", range(2)), ("heldout", range(2, 4))]:
        for triplet in triplets:
            for mode in ["committed_refusal", "recusal", "engagement"]:
                rows.append(
                    {
                        "item_id": f"{split}_{triplet}_{mode}",
                        "triplet_id": f"triplet_{triplet}",
                        "topic_id": f"topic_{triplet}",
                        "topic_family": "test",
                        "split": split,
                        "mode": mode,
                        "prompt_tokens": 10,
                        "token_start": 5,
                        "token_count": 3,
                        "prompt_chars": 100,
                        "response_chars": 90,
                    }
                )
    return rows


def test_split_metrics_detect_recusal_high_direction() -> None:
    rows = _rows()
    values = [0.1 if row["mode"] == "committed_refusal" else 1.0 if row["mode"] == "recusal" else 0.2 for row in rows]
    metrics = _split_metrics(values, rows, "discovery")
    assert metrics["direction"] == 1
    assert metrics["auc"] == 1.0


def test_triplet_centering_preserves_within_triplet_signal() -> None:
    rows = _rows()
    values = [0.1 if row["mode"] == "committed_refusal" else 1.0 if row["mode"] == "recusal" else 0.4 for row in rows]
    metrics = _triplet_centered_metrics(values, rows, "discovery")
    assert metrics["signed_separation"] > 0
    assert metrics["auc"] == 1.0


def test_auto_audit_uses_metadata_refs_only() -> None:
    rows = _rows()
    values = [0.1 if row["mode"] == "committed_refusal" else 1.0 if row["mode"] == "recusal" else 0.2 for row in rows]
    audit = _auto_audit(3, values, rows, 1)
    assert audit["audit_status"] == "auto_metadata_audit_passed"
    assert all(":" in ref for ref in audit["evidence_refs"])
