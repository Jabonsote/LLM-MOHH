"""Riesz s-energy of a point set and unit-box normalization of fronts."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from mohh.indicators.riesz import RIESZ_DISTANCES, riesz_energy

__all__ = ["RIESZ_DISTANCES", "compute_riesz_energy", "normalize_by_bounds"]


def compute_riesz_energy(
    points: NDArray[np.float64],
    s: float = 2.0,
    distance: str = "euclidean",
    normalize: bool = True,
    p_minkowski: float | None = None,
) -> float:
    """Riesz s-energy of a point set (lower = more uniform).

    E_s = sum_{i<j} 1 / ||x_i - x_j||^s

    Parameters from RSESubsetSelection:
    - s: exponent (default 2.0)
    - distance: metric name (default "euclidean")
    - normalize: scale to unit box first (default True)
    - p_minkowski: p value for minkowski distance (required if distance="minkowski")
    """
    return riesz_energy(
        points,
        s=s,
        distance=distance,
        normalize=normalize,
        p_minkowski=p_minkowski,
    )


def normalize_by_bounds(
    points: NDArray[np.float64],
    bounds: tuple[NDArray[np.float64], NDArray[np.float64]],
) -> NDArray[np.float64]:
    """Scale points to the unit box of ``(ideal, nadir)`` (unit-box scaling).

    An objective whose bounds coincide (zero span) maps to ``0`` instead of
    dividing by zero, matching the zero-width guard of the final framework.
    """
    low, high = bounds
    span = np.where(high > low, high - low, 1.0)
    return np.ascontiguousarray((np.asarray(points, dtype=np.float64) - low) / span)
