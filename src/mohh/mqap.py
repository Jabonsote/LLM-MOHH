"""Small mQAP implementation for independently specified synthetic data."""

import numpy as np
from numpy.typing import NDArray
from pymoo.core.problem import ElementwiseProblem  # type: ignore[import-untyped]


class MQAP(ElementwiseProblem):  # type: ignore[misc]
    def __init__(self, distance: NDArray[np.int64], flows: NDArray[np.int64]):
        distance = np.asarray(distance)
        flows = np.asarray(flows)
        if not np.issubdtype(distance.dtype, np.integer) or not np.issubdtype(
            flows.dtype, np.integer
        ):
            raise ValueError("distance and flows must contain integers")
        distance = distance.astype(np.int64, copy=False)
        flows = flows.astype(np.int64, copy=False)
        if distance.ndim != 2 or distance.shape[0] != distance.shape[1]:
            raise ValueError("distance must be a square matrix")
        if flows.ndim != 3 or flows.shape[0] < 2 or flows.shape[1:] != distance.shape:
            raise ValueError("flows must have shape (K, n, n), K >= 2")
        if distance.shape[0] < 2:
            raise ValueError("at least two facilities are required")
        self.distance = distance.copy()
        self.flows = flows.copy()
        super().__init__(
            n_var=len(distance), n_obj=len(flows), xl=0, xu=len(distance) - 1
        )

    def _evaluate(self, x, out, *args, **kwargs):  # type: ignore[no-untyped-def]
        raw = np.asarray(x)
        if raw.ndim != 1 or not np.issubdtype(raw.dtype, np.integer):
            raise ValueError("solution must be an integer permutation")
        permutation = raw.astype(np.int64, copy=False)
        if sorted(permutation.tolist()) != list(range(self.n_var)):
            raise ValueError("solution must be a permutation")
        assigned = self.distance[np.ix_(permutation, permutation)]
        out["F"] = np.sum(self.flows * assigned, axis=(1, 2))
