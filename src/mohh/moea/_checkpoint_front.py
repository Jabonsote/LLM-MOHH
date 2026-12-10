"""Front de-duplication for captured MOEA generation boundaries."""

from typing import Any

import numpy as np
from numpy.typing import NDArray


def unique_front(
    front: Any, solutions: Any
) -> tuple[NDArray[np.float64], NDArray[Any]]:
    """Keep the first occurrence of every objective row with its decision."""
    values = np.asarray(front, dtype=np.float64)
    decisions = np.asarray(solutions)
    seen: set[tuple[float, ...]] = set()
    indices = []
    for index, row in enumerate(values):
        key = tuple(row)
        if key not in seen:
            seen.add(key)
            indices.append(index)
    return values[indices], decisions[indices]
