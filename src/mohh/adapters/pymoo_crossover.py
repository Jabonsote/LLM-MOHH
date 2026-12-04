"""pymoo adapter for injected permutation operators."""

import numpy as np
from pymoo.core.crossover import Crossover  # type: ignore[import-untyped]

from mohh.operators.permutation import Operator, permutation_operator, pmx_pair


class PermutationCrossover(Crossover):  # type: ignore[misc]
    """Adapt a selected permutation operator to pymoo's batch contract."""

    def __init__(self, method: str, operator: Operator | None = None):
        super().__init__(2, 2, prob=1.0)
        self.method = method
        self.operator = operator or permutation_operator(method)

    def _do(self, problem, X, random_state=None, **kwargs):  # type: ignore[no-untyped-def]
        result = np.empty_like(X)
        for index in range(X.shape[1]):
            first, second = X[:, index, :]
            if self.method == "pmx":
                result[:, index] = pmx_pair(first, second, random_state)
            else:
                result[0, index] = self.operator(first, second, random_state)
                result[1, index] = self.operator(second, first, random_state)
        return result
