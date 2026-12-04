"""Permutation crossovers written for the synthetic experimental prototype."""

from typing import Callable, Mapping

import numpy as np
from numpy.typing import NDArray
from pymoo.core.crossover import Crossover  # type: ignore[import-untyped]

Permutation = NDArray[np.int64]
Operator = Callable[[Permutation, Permutation, object], Permutation]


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


def ordered_child(first: Permutation, second: Permutation, rng: object) -> Permutation:
    """Order crossover using two cuts sampled from the supplied RNG."""
    points = sorted(rng.choice(len(first) + 1, 2, replace=False))  # type: ignore[attr-defined]
    left, right = int(points[0]), int(points[1])
    child = np.full(len(first), -1, dtype=np.int64)
    child[left:right] = first[left:right]
    remaining = [int(value) for value in second if value not in child]
    positions = [index for index, value in enumerate(child) if value == -1]
    child[positions] = remaining
    return child


def _cycle(first: Permutation, second: Permutation, _: object) -> Permutation:
    return cycle_child(first, second)


def _pmx(first: Permutation, second: Permutation, rng: object) -> Permutation:
    points = sorted(rng.choice(len(first) + 1, 2, replace=False))  # type: ignore[attr-defined]
    return pmx_child(first, second, int(points[0]), int(points[1]))


def _pmx_pair(
    first: Permutation, second: Permutation, rng: object
) -> tuple[Permutation, Permutation]:
    """Generate both PMX children from one shared pair of cuts."""
    points = sorted(rng.choice(len(first) + 1, 2, replace=False))  # type: ignore[attr-defined]
    left, right = int(points[0]), int(points[1])
    return (
        pmx_child(first, second, left, right),
        pmx_child(second, first, left, right),
    )


def _ox(first: Permutation, second: Permutation, rng: object) -> Permutation:
    return ordered_child(first, second, rng)


OPERATORS: Mapping[str, Operator] = {"cx": _cycle, "pmx": _pmx, "ox": _ox}


def permutation_operator(name: str) -> Operator:
    """Resolve a registered operator without exposing pymoo to the domain."""
    try:
        return OPERATORS[name]
    except KeyError as error:
        raise ValueError(f"unsupported crossover: {name}") from error


class PermutationCrossover(Crossover):  # type: ignore[misc]
    """Adapt any registered permutation operator to pymoo."""

    def __init__(self, method: str):
        super().__init__(2, 2, prob=1.0)
        self.method = method
        self.operator = permutation_operator(method)

    def _do(self, problem, X, random_state=None, **kwargs):  # type: ignore[no-untyped-def]
        result = np.empty_like(X)
        for index in range(X.shape[1]):
            first, second = X[:, index, :]
            if self.method == "pmx":
                result[:, index] = _pmx_pair(first, second, random_state)
            else:
                result[0, index] = self.operator(first, second, random_state)
                result[1, index] = self.operator(second, first, random_state)
        return result
