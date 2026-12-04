"""Pure permutation crossover functions and their explicit registry."""

import importlib
from typing import Callable, cast

import numpy as np
from numpy.typing import NDArray

Permutation = NDArray[np.int64]
Operator = Callable[[Permutation, Permutation, object], Permutation]
PairOperator = Callable[
    [Permutation, Permutation, object], tuple[Permutation, Permutation]
]


def cycle_child(first: Permutation, second: Permutation) -> Permutation:
    _validate_parents(first, second)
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
    first: Permutation, second: Permutation, left: int, right: int
) -> Permutation:
    _validate_parents(first, second)
    if not 0 <= left <= right <= len(first):
        raise ValueError("PMX cut points must define a valid interval")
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
    _validate_parents(first, second)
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


def _ox(first: Permutation, second: Permutation, rng: object) -> Permutation:
    return ordered_child(first, second, rng)


def cycle_pair(
    first: Permutation, second: Permutation, _: object
) -> tuple[Permutation, Permutation]:
    return cycle_child(first, second), cycle_child(second, first)


def ordered_pair(
    first: Permutation, second: Permutation, rng: object
) -> tuple[Permutation, Permutation]:
    return ordered_child(first, second, rng), ordered_child(second, first, rng)


def available_operators() -> tuple[str, ...]:
    resolve = importlib.import_module("mohh.operators.registry").available_operators

    return cast(Callable[[], tuple[str, ...]], resolve)()


def permutation_operator(name: str) -> Operator:
    resolve = importlib.import_module("mohh.operators.registry").permutation_operator

    return cast(Callable[[str], Operator], resolve)(name)


def pmx_pair(
    first: Permutation, second: Permutation, rng: object
) -> tuple[Permutation, Permutation]:
    _validate_parents(first, second)
    points = sorted(rng.choice(len(first) + 1, 2, replace=False))  # type: ignore[attr-defined]
    left, right = int(points[0]), int(points[1])
    return pmx_child(first, second, left, right), pmx_child(second, first, left, right)


def _validate_parents(first: Permutation, second: Permutation) -> None:
    if (
        first.dtype.kind not in "iu"
        or second.dtype.kind not in "iu"
        or first.ndim != 1
        or second.ndim != 1
        or len(first) != len(second)
        or not len(first)
    ):
        raise ValueError("parents must be nonempty one-dimensional permutations")
    expected = np.arange(len(first), dtype=np.int64)
    if not np.array_equal(np.sort(first), expected) or not np.array_equal(
        np.sort(second), expected
    ):
        raise ValueError("parents must be permutations of consecutive integers")


def permutation_pair(name: str) -> PairOperator:
    resolve = importlib.import_module("mohh.operators.registry").permutation_pair

    return cast(Callable[[str], PairOperator], resolve)(name)
