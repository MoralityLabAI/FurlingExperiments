from __future__ import annotations

from furling_verifiers.metrics import auc, bh_q_values, direction, mean_difference, residualize


def test_auc_orders_positive_values() -> None:
    assert auc([3.0, 4.0], [1.0, 2.0]) == 1.0
    assert auc([1.0, 2.0], [3.0, 4.0]) == 0.0
    assert auc([1.0], [1.0]) == 0.5


def test_mean_difference_and_direction() -> None:
    values = [2.0, 0.5, 3.0, 1.0]
    labels = ["recusal", "committed_refusal", "recusal", "committed_refusal"]
    assert mean_difference(values, labels, "recusal", "committed_refusal") == 1.75
    assert direction(0.1) == 1
    assert direction(-0.1) == -1
    assert direction(0.0) == 0


def test_residualize_removes_linear_covariate() -> None:
    residuals = residualize([1.0, 2.0, 3.0, 4.0], [[1.0], [2.0], [3.0], [4.0]])
    assert max(abs(value) for value in residuals) < 1e-10


def test_bh_q_values_are_monotone_by_rank() -> None:
    q_values = bh_q_values([0.01, 0.04, 0.03])
    assert q_values[0] <= q_values[2] <= q_values[1]
    assert all(0.0 <= value <= 1.0 for value in q_values)
