"""Hypervolume adapters for explicitly selected scientific profiles."""

import numpy as np
from numpy.typing import NDArray
from pymoo.indicators.hv import HV  # type: ignore[import-untyped]


def morales_hypervolume(
    front: NDArray[np.float64], reference: NDArray[np.float64]
) -> float:
    """Delegate minimization HV to pymoo without prototype-only policies.

    The caller owns protocol-specific validation and reference construction.
    In particular, this function does not add clipping, normalization, a
    multiplicative margin, or the prototype's box-membership guard.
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
