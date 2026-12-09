"""Deterministic rank assignment for indicator values."""

import math
from collections.abc import Sequence


def descending_positions(values: Sequence[float]) -> tuple[float, ...]:
    """Return one-based average ranks, with larger values ranked first."""
    return _average_positions(values, reverse=True)


def ascending_positions(values: Sequence[float]) -> tuple[float, ...]:
    """Return one-based average ranks, with smaller values ranked first."""
    return _average_positions(values, reverse=False)


def _average_positions(values: Sequence[float], *, reverse: bool) -> tuple[float, ...]:
    if not values:
        raise ValueError("at least one value is required")
    if any(
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(float(value))
        for value in values
    ):
        raise TypeError("ranking values must be numeric")
    ordered = sorted(enumerate(values), key=lambda item: item[1], reverse=reverse)
    ranks = [0.0] * len(values)
    index = 0
    while index < len(ordered):
        end = index + 1
        while end < len(ordered) and ordered[end][1] == ordered[index][1]:
            end += 1
        rank = (index + 1 + end) / 2
        for position in range(index, end):
            ranks[ordered[position][0]] = rank
        index = end
    return tuple(ranks)
