"""Hypervolume adapters for explicitly selected scientific profiles."""

import numpy as np
from numpy.typing import NDArray
from pymoo.indicators.hv import HV  # type: ignore[import-untyped]


def hypervolume(front: NDArray[np.float64], reference: NDArray[np.float64]) -> float:
    """Measure the dominated objective-space region for minimization.

    For front ``F`` and reference point ``r``, this is the Lebesgue measure
    of ``union(y in F) [y_1, r_1] x ... x [y_k, r_k]``. The caller owns
    reference-point construction. No normalization, clipping, or margin is
    applied here.
    """
    points = np.asarray(front, dtype=np.float64)
    ref = np.asarray(reference, dtype=np.float64)
    if (
        points.ndim != 2
        or points.shape[0] == 0
        or ref.ndim != 1
        or points.shape[1] != ref.size
        or not np.isfinite(points).all()
        or not np.isfinite(ref).all()
    ):
        raise ValueError("front and reference dimensions must match")
    return float(HV(ref_point=ref)(points))
