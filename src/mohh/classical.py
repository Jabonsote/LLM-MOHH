"""Permutation crossovers written for the synthetic experimental prototype."""

import numpy as np
from numpy.typing import NDArray
from pymoo.core.crossover import Crossover  # type: ignore[import-untyped]


def cycle_child(
    first: NDArray[np.int64], second: NDArray[np.int64]
) -> NDArray[np.int64]:
    """Alternate cycles of the parental permutation mapping."""
    child = second.copy()
    position = {int(value): index for index, value in enumerate(first)}
    visited: set[int] = set()
    cycle = 0
    for start in range(len(first)):
        if start in visited:
            continue
        index = start
        while index not in visited:
            visited.add(index)
            if cycle % 2 == 0:
                child[index] = first[index]
            index = position[int(second[index])]
        cycle += 1
    return child


def pmx_child(
    first: NDArray[np.int64], second: NDArray[np.int64], left: int, right: int
) -> NDArray[np.int64]:
    """Partially mapped crossover, preserving first[left:right]."""
    child = np.full(len(first), -1, dtype=np.int64)
    child[left:right] = first[left:right]
    position = {int(value): index for index, value in enumerate(second)}
    segment = set(int(value) for value in first[left:right])
    for index in range(left, right):
        value = int(second[index])
        if value in segment:
            continue
        target = index
        while left <= target < right:
            target = position[int(first[target])]
        child[target] = value
    for index in range(len(first)):
        if child[index] == -1:
            child[index] = second[index]
    return child


class PermutationCrossover(Crossover):  # type: ignore[misc]
    """Adapt the two pure crossover implementations to pymoo."""

    def __init__(self, method: str):
        if method not in {"cx", "pmx"}:
            raise ValueError("unsupported crossover")
        super().__init__(2, 2, prob=1.0)
        self.method = method

    def _do(self, problem, X, random_state=None, **kwargs):  # type: ignore[no-untyped-def]
        result = np.empty_like(X)
        for index in range(X.shape[1]):
            first, second = X[:, index, :]
            if self.method == "cx":
                result[0, index] = cycle_child(first, second)
                result[1, index] = cycle_child(second, first)
            else:
                points = sorted(random_state.choice(len(first) + 1, 2, replace=False))
                left, right = int(points[0]), int(points[1])
                result[0, index] = pmx_child(first, second, left, right)
                result[1, index] = pmx_child(second, first, left, right)
        return result
