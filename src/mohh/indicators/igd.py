"""Inverted generational distance as an auxiliary minimization indicator."""

import numpy as np
from numpy.typing import NDArray
from pymoo.indicators.igd import IGD  # type: ignore[import-untyped]


def inverted_generational_distance(
    front: NDArray[np.float64], reference_front: NDArray[np.float64]
) -> float:
    """Calculate IGD against an explicit, finite reference front."""
    points = np.asarray(front, dtype=np.float64)
    reference = np.asarray(reference_front, dtype=np.float64)
    if (
        points.ndim != 2
        or reference.ndim != 2
        or points.shape[1] != reference.shape[1]
        or reference.shape[0] == 0
        or not np.isfinite(points).all()
        or not np.isfinite(reference).all()
    ):
        raise ValueError(
            "fronts must be finite nonempty matrices with matching dimensions"
        )
    return float(IGD(reference)(points))
