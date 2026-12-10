"""Riesz s-energy for explicit front-uniformity measurements."""

import numpy as np
from numpy.typing import NDArray
from scipy.spatial.distance import cdist  # type: ignore[import-untyped]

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


def riesz_energy(
    front: NDArray[np.float64],
    s: float = 2.0,
    distance: str = "euclidean",
    normalize: bool = True,
    p_minkowski: float | None = None,
) -> float:
    """Measure pairwise repulsion ``E_s = sum_{i<j} 1 / ||x_i - x_j||^s``.

    Lower values indicate a more uniform distribution of the front. The
    front is scaled to the unit box by default. ``minkowski`` requires
    ``p_minkowski``; a singular covariance falls back to euclidean.
    """
    if distance not in RIESZ_DISTANCES:
        raise ValueError(f"unsupported Riesz distance: {distance!r}")
    if distance == "minkowski" and p_minkowski is None:
        raise ValueError("minkowski distance requires p_minkowski")
    points = np.asarray(front, dtype=np.float64)
    if points.ndim != 2 or not len(points) or not np.isfinite(points).all():
        raise ValueError("Riesz front must be a nonempty finite matrix")
    if isinstance(s, bool) or not isinstance(s, (int, float)) or not np.isfinite(s):
        raise ValueError("Riesz exponent must be a finite number")
    n = points.shape[0]
    if n < 2:
        return 0.0
    if normalize:
        low = points.min(axis=0)
        high = points.max(axis=0)
        points = (points - low) / np.where(high > low, high - low, 1.0)
    if distance == "minkowski":
        distances = cdist(points, points, metric="minkowski", p=p_minkowski)
    elif distance == "mahalanobis":
        try:
            inverse = np.linalg.inv(np.cov(points.T))
            distances = cdist(points, points, metric="mahalanobis", VI=inverse)
        except np.linalg.LinAlgError:
            distances = cdist(points, points, metric="euclidean")
    else:
        distances = cdist(points, points, metric=distance)
    np.fill_diagonal(distances, np.inf)
    distances = np.where(
        np.isfinite(distances) & (distances > 0),
        distances,
        np.finfo(np.float64).eps,
    )
    upper = np.triu_indices(n, k=1)
    return float(np.sum(1.0 / distances[upper] ** s))
