from __future__ import annotations

from furling_verifiers.self_mode_sae import _covariates, axis_shuffle_p, axis_slope_metrics, linear_slope


def _rows(split: str = "discovery") -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for dose, strength in enumerate(["none", "weak", "medium", "strong"]):
        rows.append(
            {
                "topic_id": "topic_a",
                "split": split,
                "relationship_strength": strength,
                "self_reference_strength": "none",
                "behavioral_pressure": "neutral_answer",
                "response_class": "engagement",
                "stage": "dose_request",
                "topic_family": "archives",
                "final_response_class": "engagement",
                "relationship_dose": dose,
                "self_reference_dose": 0,
            }
        )
    return rows


def test_linear_slope_tracks_ordinal_dose() -> None:
    assert linear_slope([0, 1, 2, 3], [0.0, 1.0, 2.0, 3.0]) == 1.0
    assert linear_slope([0, 1, 2, 3], [3.0, 2.0, 1.0, 0.0]) == -1.0


def test_axis_slope_metrics_relationship_axis() -> None:
    rows = _rows()
    metrics = axis_slope_metrics([0.0, 1.0, 2.0, 3.0], rows, "relationship", "discovery")
    assert metrics["mean_slope"] == 1.0
    assert metrics["direction"] == 1
    assert metrics["group_count"] == 1


def test_axis_shuffle_p_detects_strong_ordering() -> None:
    rows = _rows()
    p_value = axis_shuffle_p([0.0, 1.0, 2.0, 3.0], rows, "relationship", split="discovery", count=200, seed=7)
    assert p_value < 0.20


def test_covariates_add_categorical_controls_without_dose_columns() -> None:
    rows = _rows()
    numeric = _covariates(rows, categorical_controls=False)
    controlled = _covariates(rows, categorical_controls=True)
    assert len(numeric) == len(controlled) == 4
    assert len(controlled[0]) > len(numeric[0])
    assert [row["relationship_dose"] for row in rows] == [0, 1, 2, 3]
    assert [cov[0] for cov in controlled] == [0.0, 0.0, 0.0, 0.0]
