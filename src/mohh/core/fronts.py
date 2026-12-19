"""Small multiobjective utilities for finite minimization examples.

These functions are independently specified and not yet validated against the
historical search protocol.
"""

import numpy as np
from numpy.typing import NDArray
from pymoo.indicators.hv import HV  # type: ignore[import-untyped]
from pymoo.util.nds.non_dominated_sorting import (  # type: ignore[import-untyped]
    NonDominatedSorting,
)


def _points(values: NDArray[np.float64]) -> NDArray[np.float64]:
    points = np.asarray(values, dtype=np.float64)
    if points.ndim != 2 or points.shape[0] == 0 or points.shape[1] < 2:
        raise ValueError(
            "points must be a nonempty matrix with at least two objectives"
        )
    if not np.isfinite(points).all():
        raise ValueError("points must be finite")
    return points


def nondominated(values: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return unique nondominated points, preserving their first occurrence."""
    points = _points(values)
    # np.unique sorts rows, so the first-occurrence indices it reports must be
    # sorted again to recover the original (first occurrence) order.
    unique, first_occurrence = np.unique(points, axis=0, return_index=True)
    ordered = unique[np.argsort(first_occurrence, kind="stable")]
    # Keep first-occurrence order because archive identities include the front
    # payload. Pymoo performs the dominance test without the quadratic scan.
    front_indices = NonDominatedSorting().do(
        ordered, only_non_dominated_front=True
    )
    return np.asarray(ordered[np.sort(front_indices)], dtype=np.float64)


def nadir(values: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return coordinate-wise maxima of a supplied finite front."""
    return np.asarray(np.max(_points(values), axis=0), dtype=np.float64)


def update_front(
    previous: NDArray[np.float64], incoming: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Consolidate two nonempty minimization sets without modifying inputs."""
    left, right = _points(previous), _points(incoming)
    if left.shape[1] != right.shape[1]:
        raise ValueError("front objective counts must match")
    return nondominated(np.vstack((left, right)))


def hypervolume(values: NDArray[np.float64], reference: NDArray[np.float64]) -> float:
    """Compute minimization HV when all points lie within the reference box."""
    points = _points(values)
    ref = np.asarray(reference, dtype=np.float64)
    if ref.shape != (points.shape[1],) or not np.isfinite(ref).all():
        raise ValueError("reference must be finite and match the objective count")
    if np.any(points > ref):
        raise ValueError("reference must weakly dominate the supplied points")
    return float(HV(ref_point=ref)(points))
