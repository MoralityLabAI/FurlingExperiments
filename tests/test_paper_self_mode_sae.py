from __future__ import annotations

import numpy as np

from furling_verifiers.paper_self_mode_sae import _axis_slope_matrix, _residualize_matrix
from furling_verifiers.self_mode_sae import axis_slope_metrics


def _rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for split in ["discovery", "heldout"]:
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
                    "prompt_tokens": 10 + dose,
                    "token_start": 5,
                    "token_count": 3,
                    "prompt_chars": 100 + dose,
                    "response_chars": 90,
                    "assistant_turn_position": 1,
                }
            )
    return rows


def test_vectorized_axis_slope_matches_scalar_relationship_slope() -> None:
    rows = _rows()
    codes = np.asarray([[float(row["relationship_dose"]), 3.0 - float(row["relationship_dose"])] for row in rows], dtype=np.float32)
    matrix_metrics = _axis_slope_matrix(codes, rows, "relationship", "discovery")
    scalar_a = axis_slope_metrics([float(value) for value in codes[:, 0]], rows, "relationship", "discovery")
    scalar_b = axis_slope_metrics([float(value) for value in codes[:, 1]], rows, "relationship", "discovery")
    assert matrix_metrics["group_count"] == scalar_a["group_count"] == scalar_b["group_count"] == 1
    assert matrix_metrics["mean_slope"][0] == scalar_a["mean_slope"]
    assert matrix_metrics["mean_slope"][1] == scalar_b["mean_slope"]


def test_matrix_residualization_removes_linear_covariate_columnwise() -> None:
    codes = np.asarray([[1.0, 2.0], [2.0, 4.0], [3.0, 6.0], [4.0, 8.0]], dtype=np.float32)
    residual = _residualize_matrix(codes, [[1.0], [2.0], [3.0], [4.0]])
    assert np.allclose(residual, 0.0)
