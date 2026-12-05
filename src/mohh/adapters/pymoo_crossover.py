"""pymoo adapter for injected permutation operators."""

import numpy as np
from pymoo.core.crossover import Crossover  # type: ignore[import-untyped]

from mohh.operators.permutation import PairOperator


class PermutationCrossover(Crossover):  # type: ignore[misc]
    """Adapt a selected permutation operator to pymoo's batch contract."""

    def __init__(self, operator: PairOperator, prob: float = 1.0):
        if not callable(operator):
            raise TypeError("permutation crossover operator must be callable")
        if isinstance(prob, bool) or not isinstance(prob, (int, float)):
            raise ValueError("crossover probability must be between 0 and 1")
        if not np.isfinite(prob) or not 0 <= prob <= 1:
            raise ValueError("crossover probability must be between 0 and 1")
        super().__init__(2, 2, prob=float(prob))
        self.operator = operator

    def _do(self, problem, X, random_state=None, **kwargs):  # type: ignore[no-untyped-def]
        result = np.empty_like(X)
        for index in range(X.shape[1]):
            first, second = X[:, index, :]
            result[:, index] = self.operator(first, second, random_state)
        return result
