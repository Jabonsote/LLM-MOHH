"""Reference-compatible front construction for final HV normalization."""

from typing import cast

import numpy as np
from numpy.typing import NDArray
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting  # type: ignore[import-untyped]


def reference_hv_frame(points: NDArray[np.float64]) -> NDArray[np.float64]:
    """Deduplicate and remove small nondominated layers as in the reference."""
    remaining = np.unique(points, axis=0)
    sorter = NonDominatedSorting()
    front = _front(remaining, sorter)
    while len(front) <= 2 and len(remaining) > len(front):
        keep = np.ones(len(remaining), dtype=bool)
        keep[sorter.do(remaining, only_non_dominated_front=True)] = False
        remaining = remaining[keep]
        if not len(remaining):
            break
        front = _front(remaining, sorter)
    return np.asarray(front, dtype=np.float64)


def _front(
    points: NDArray[np.float64], sorter: NonDominatedSorting
) -> NDArray[np.float64]:
    indices = sorter.do(points, only_non_dominated_front=True)
    return cast(NDArray[np.float64], points[indices])
