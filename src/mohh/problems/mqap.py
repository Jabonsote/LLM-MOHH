"""Mathematical multiobjective quadratic assignment problem."""

from typing import cast

import numpy as np
from numpy.typing import NDArray


class MQAP:
    """Finite minimization problem over facility permutations."""

    representation = "permutation"

    def __init__(self, distance: NDArray[np.int64], flows: NDArray[np.int64]):
        distance = _matrix(distance, "distance")
        flows = np.asarray(flows)
        if not np.issubdtype(flows.dtype, np.integer):
            raise ValueError("flows must contain integers")
        if flows.ndim != 3 or flows.shape[0] < 2 or flows.shape[1:] != distance.shape:
            raise ValueError("flows must have shape (K, n, n), K >= 2")
        if distance.shape[0] < 2:
            raise ValueError("at least two facilities are required")
        self.distance = distance.copy()
        self.flows = flows.astype(np.int64, copy=True)
        self.n_var = distance.shape[0]
        self.n_obj = flows.shape[0]

    def evaluate(self, solution: NDArray[np.int64]) -> NDArray[np.int64]:
        """Return objective values for one valid permutation."""
        raw = np.asarray(solution)
        if raw.ndim != 1 or not np.issubdtype(raw.dtype, np.integer):
            raise ValueError("solution must be an integer permutation")
        permutation = raw.astype(np.int64, copy=False)
        if sorted(permutation.tolist()) != list(range(self.n_var)):
            raise ValueError("solution must be a permutation")
        assigned = self.distance[np.ix_(permutation, permutation)]
        return cast(NDArray[np.int64], np.sum(self.flows * assigned, axis=(1, 2)))


def _matrix(values: NDArray[np.int64], name: str) -> NDArray[np.int64]:
    array = np.asarray(values)
    if not np.issubdtype(array.dtype, np.integer):
        raise ValueError(f"{name} must contain integers")
    if array.ndim != 2 or array.shape[0] != array.shape[1]:
        raise ValueError(f"{name} must be a square matrix")
    return array.astype(np.int64, copy=False)
