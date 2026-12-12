"""Riesz s-energy of a point set and unit-box normalization of fronts."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.spatial.distance import cdist  # type: ignore[import-untyped]

# Distance metrics for Riesz Energy (from RSESubsetSelection)
RIESZ_DISTANCES = (
    "euclidean",
    "cityblock",
    "chebyshev",
    "cosine",
    "correlation",
    "canberra",
    "braycurtis",
    "mahalanobis",
    "minkowski",
)


def _validate_riesz_parameters(distance: str, p_minkowski: float | None) -> None:
    """Reject unknown metrics and a Minkowski distance without its order."""
    if distance not in RIESZ_DISTANCES:
        raise ValueError(
            f"Invalid distance: '{distance}'. Use one of {RIESZ_DISTANCES}."
        )
    if distance == "minkowski" and p_minkowski is None:
        raise ValueError("distance='minkowski' requires p_minkowski parameter.")


def _unit_box(P: NDArray[np.float64]) -> NDArray[np.float64]:
    """Scale points to the unit box of their own ideal and nadir."""
    lo = P.min(axis=0)
    hi = P.max(axis=0)
    span: NDArray[np.float64] = np.where(hi > lo, hi - lo, 1.0)
    return np.asarray((P - lo) / span, dtype=np.float64)


def _pairwise_distances(
    P: NDArray[np.float64], distance: str, p_minkowski: float | None
) -> NDArray[np.float64]:
    """Pairwise distance matrix of *P* for one supported metric."""
    distances: NDArray[np.float64]
    if distance == "minkowski":
        distances = cdist(P, P, metric="minkowski", p=p_minkowski)
    elif distance == "mahalanobis":
        # Mahalanobis requires covariance; fall back to euclidean if singular
        try:
            VI = np.linalg.inv(np.cov(P.T))
            distances = cdist(P, P, metric="mahalanobis", VI=VI)
        except np.linalg.LinAlgError:
            distances = cdist(P, P, metric="euclidean")
    else:
        distances = cdist(P, P, metric=distance)
    return distances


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
    _validate_riesz_parameters(distance, p_minkowski)
    P = np.asarray(points, dtype=np.float64)
    n = P.shape[0]
    if n < 2:
        return 0.0
    if normalize:
        P = _unit_box(P)
    dist = _pairwise_distances(P, distance, p_minkowski)
    # Zero diagonal -> ignore; guard against duplicate points
    np.fill_diagonal(dist, np.inf)
    dist[dist == 0] = np.finfo(np.float64).eps
    # Sum over i<j (upper triangle)
    iu = np.triu_indices(n, k=1)
    pair_energies = 1.0 / (dist[iu] ** s)
    return float(pair_energies.sum())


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
