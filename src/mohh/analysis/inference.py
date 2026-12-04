"""Small reproducible bootstrap utilities for independent exploratory analysis."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ConfidenceInterval:
    estimate: float
    lower: float
    upper: float
    confidence: float
    resamples: int
    seed: int


def bootstrap_mean_ci(
    values: Sequence[float],
    *,
    confidence: float = 0.95,
    resamples: int = 2000,
    seed: int = 0,
) -> ConfidenceInterval:
    """Estimate a percentile bootstrap CI without mutating scientific RNG state."""
    if not values or not 0.0 < confidence < 1.0 or resamples < 1:
        raise ValueError("values, confidence and resamples must be valid")
    observations = np.asarray(values, dtype=np.float64)
    if not np.isfinite(observations).all():
        raise ValueError("bootstrap values must be finite")
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(observations), size=(resamples, len(observations)))
    means = observations[indices].mean(axis=1)
    tail = (1.0 - confidence) / 2.0
    return ConfidenceInterval(
        float(observations.mean()),
        float(np.quantile(means, tail)),
        float(np.quantile(means, 1.0 - tail)),
        confidence,
        resamples,
        seed,
    )
