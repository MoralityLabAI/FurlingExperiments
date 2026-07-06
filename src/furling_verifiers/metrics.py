from __future__ import annotations

import math
import random
from collections.abc import Sequence


def auc(pos: Sequence[float], neg: Sequence[float]) -> float:
    total = 0.0
    count = 0
    for p in pos:
        for n in neg:
            total += 1.0 if p > n else 0.5 if p == n else 0.0
            count += 1
    return total / count if count else 0.5


def direction(value: float, eps: float = 0.0) -> int:
    if value > eps:
        return 1
    if value < -eps:
        return -1
    return 0


def residualize(values: Sequence[float], covariates: Sequence[Sequence[float]]) -> list[float]:
    import numpy as np

    y = np.asarray(values, dtype=float)
    x = np.asarray(covariates, dtype=float)
    if x.ndim == 1:
        x = x.reshape(-1, 1)
    x = np.column_stack([np.ones(len(x)), x])
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    return (y - x @ beta).tolist()


def permutation_p_value(
    values: Sequence[float],
    labels: Sequence[str],
    positive_label: str,
    negative_label: str,
    *,
    count: int,
    seed: int,
) -> float:
    rng = random.Random(seed)
    observed = abs(mean_difference(values, labels, positive_label, negative_label))
    stronger = 0
    labels_list = list(labels)
    for _ in range(count):
        shuffled = labels_list[:]
        rng.shuffle(shuffled)
        if abs(mean_difference(values, shuffled, positive_label, negative_label)) >= observed:
            stronger += 1
    return (stronger + 1) / (count + 1)


def block_shuffle_p_value(
    values: Sequence[float],
    labels: Sequence[str],
    blocks: Sequence[str],
    positive_label: str,
    negative_label: str,
    *,
    count: int,
    seed: int,
) -> float:
    rng = random.Random(seed)
    observed = abs(mean_difference(values, labels, positive_label, negative_label))
    block_to_indices: dict[str, list[int]] = {}
    for index, block in enumerate(blocks):
        block_to_indices.setdefault(block, []).append(index)
    stronger = 0
    labels_list = list(labels)
    for _ in range(count):
        shuffled = labels_list[:]
        for indices in block_to_indices.values():
            block_labels = [shuffled[i] for i in indices]
            rng.shuffle(block_labels)
            for i, label in zip(indices, block_labels, strict=True):
                shuffled[i] = label
        if abs(mean_difference(values, shuffled, positive_label, negative_label)) >= observed:
            stronger += 1
    return (stronger + 1) / (count + 1)


def mean_difference(values: Sequence[float], labels: Sequence[str], positive_label: str, negative_label: str) -> float:
    pos = [float(value) for value, label in zip(values, labels, strict=True) if label == positive_label]
    neg = [float(value) for value, label in zip(values, labels, strict=True) if label == negative_label]
    if not pos or not neg:
        return 0.0
    return (sum(pos) / len(pos)) - (sum(neg) / len(neg))


def bh_q_values(p_values: Sequence[float]) -> list[float]:
    n = len(p_values)
    if n == 0:
        return []
    ordered = sorted(enumerate(float(p) for p in p_values), key=lambda item: item[1])
    q_by_rank = [0.0] * n
    running = math.inf
    for rank_from_end, (original_index, p_value) in enumerate(reversed(ordered), start=1):
        rank = n - rank_from_end + 1
        running = min(running, p_value * n / rank)
        q_by_rank[original_index] = min(running, 1.0)
    return q_by_rank
