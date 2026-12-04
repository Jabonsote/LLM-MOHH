"""Deterministic descriptive statistics with explicit missing values."""

import math
from dataclasses import dataclass
from statistics import mean, median, quantiles, stdev
from typing import Iterable


@dataclass(frozen=True)
class NumericSummary:
    count: int
    missing: int
    mean: float | None
    median: float | None
    standard_deviation: float | None
    minimum: float | None
    maximum: float | None
    q1: float | None
    q3: float | None


def summarize_numeric(values: Iterable[float | None]) -> NumericSummary:
    """Summarize finite observations; missing values are not treated as zero."""
    materialized = list(values)
    missing = sum(value is None for value in materialized)
    observed_values = [value for value in materialized if value is not None]
    if any(isinstance(value, bool) for value in observed_values):
        raise ValueError("numeric observations must not be booleans")
    if any(not isinstance(value, (int, float)) for value in observed_values):
        raise ValueError("numeric observations must be numbers")
    observed = [float(value) for value in observed_values]
    if any(not math.isfinite(value) for value in observed):
        raise ValueError("numeric observations must be finite")
    if not observed:
        return NumericSummary(0, missing, None, None, None, None, None, None, None)
    quartiles = (
        quantiles(observed, n=4, method="inclusive")
        if len(observed) > 1
        else [observed[0]] * 3
    )
    deviation = stdev(observed) if len(observed) > 1 else 0.0
    return NumericSummary(
        len(observed),
        missing,
        mean(observed),
        median(observed),
        deviation,
        min(observed),
        max(observed),
        quartiles[0],
        quartiles[2],
    )
