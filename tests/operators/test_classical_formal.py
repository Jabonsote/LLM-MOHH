"""Formal audit tests for CX, PMX, and OX against Chips-n-Salsa semantics.

The deterministic vectors come from the examples in the Chips-n-Salsa operator
documentation.  The exhaustive checks cover every ordered parent pair for
permutations of size at most five.
"""

import itertools

import numpy as np
import pytest

from mohh.adapters.pymoo_crossover import PermutationCrossover
from mohh.operators.permutation import (
    _cycle_child_at,
    _ordered_child_at,
    _pmx_child_unchecked,
    cycle_pair,
    ordered_pair,
    pmx_pair,
)
from mohh.operators.registry import permutation_operator, permutation_pair


class FixedRng:
    """Minimal RNG double for deterministic operator audits."""

    def __init__(self, *, index: int = 0, points: tuple[int, int] | None = None):
        self.index = index
        self.points = None if points is None else iter(points)
        self.integer_calls: list[int] = []

    def integers(self, high: int) -> int:
        self.integer_calls.append(high)
        if self.points is None:
            return self.index
        try:
            return next(self.points)
        except StopIteration:
            return self.index


def _chips_parents() -> tuple[np.ndarray, np.ndarray]:
    return (
        np.array([0, 1, 2, 3, 4, 5, 6, 7]),
        np.array([1, 2, 0, 5, 6, 7, 4, 3]),
    )


def _reference_cx(
    first: np.ndarray, second: np.ndarray, start: int
) -> tuple[np.ndarray, np.ndarray]:
    inverse = np.empty(len(first), dtype=np.int64)
    inverse[first] = np.arange(len(first))
    cycle = []
    index = start
    while index not in cycle:
        cycle.append(index)
        index = int(inverse[second[index]])
    child_first, child_second = first.copy(), second.copy()
    for index in cycle:
        child_first[index], child_second[index] = second[index], first[index]
    return child_first, child_second


def _reference_ox_child(
    first: np.ndarray, second: np.ndarray, left: int, right: int
) -> np.ndarray:
    child = np.full(len(first), -1, dtype=np.int64)
    child[left : right + 1] = first[left : right + 1]
    selected = set(int(value) for value in first[left : right + 1])
    remaining = [int(value) for value in second if int(value) not in selected]
    slots = list(range(right + 1, len(first))) + list(range(0, left))
    child[slots] = remaining
    return child


def _reference_pmx(
    first: np.ndarray, second: np.ndarray, left: int, right: int
) -> tuple[np.ndarray, np.ndarray]:
    child_first, child_second = first.copy(), second.copy()
    old_first = first[left : right + 1].copy()
    old_second = second[left : right + 1].copy()
    inverse_first = np.empty(len(first), dtype=np.int64)
    inverse_second = np.empty(len(second), dtype=np.int64)
    inverse_first[first] = np.arange(len(first))
    inverse_second[second] = np.arange(len(second))
    for offset, index in enumerate(range(left, right + 1)):
        target = int(inverse_first[old_second[offset]])
        if index != target:
            child_first[index], child_first[target] = (
                child_first[target],
                child_first[index],
            )
            inverse_first[child_first[target]] = target
            inverse_first[old_second[offset]] = index
        target = int(inverse_second[old_first[offset]])
        if index != target:
            child_second[index], child_second[target] = (
                child_second[target],
                child_second[index],
            )
            inverse_second[child_second[target]] = target
            inverse_second[old_first[offset]] = index
    return child_first, child_second


def test_cx_matches_chips_example_for_selected_cycle():
    first, second = _chips_parents()

    child_first = _cycle_child_at(first, second, 3)
    child_second = _cycle_child_at(second, first, 3)

    assert child_first.tolist() == [0, 1, 2, 5, 4, 7, 6, 3]
    assert child_second.tolist() == [1, 2, 0, 3, 6, 5, 4, 7]


def test_single_child_cx_registry_forwards_its_random_generator():
    first, second = _chips_parents()
    rng = FixedRng(index=3)

    child = permutation_operator("cx")(first, second, rng)

    assert child.tolist() == [0, 1, 2, 5, 4, 7, 6, 3]
    assert rng.integer_calls == [len(first)]


def test_ox_matches_chips_example_for_selected_segment():
    first, second = _chips_parents()

    child_first = _ordered_child_at(first, second, 2, 5)
    child_second = _ordered_child_at(second, first, 2, 5)

    assert child_first.tolist() == [6, 7, 2, 3, 4, 1, 0, 5]
    assert child_second.tolist() == [4, 7, 0, 5, 6, 1, 2, 3]


def test_pmx_matches_chips_example_for_selected_segment():
    first, second = _chips_parents()

    child_first = _pmx_child_unchecked(second, first, 2, 5)
    child_second = _pmx_child_unchecked(first, second, 2, 5)

    assert child_first.tolist() == [2, 1, 0, 5, 6, 3, 4, 7]
    assert child_second.tolist() == [1, 0, 2, 3, 4, 7, 6, 5]


@pytest.mark.parametrize("name", ("cx", "pmx", "ox"))
def test_pair_operators_match_independent_chips_oracle_exhaustively(name: str):
    for size in range(1, 6):
        parents = tuple(
            np.asarray(item, dtype=np.int64)
            for item in itertools.permutations(range(size))
        )
        for first in parents:
            for second in parents:
                if name == "cx":
                    for start in range(size):
                        actual = cycle_pair(first, second, FixedRng(index=start))
                        expected = _reference_cx(first, second, start)
                        assert all(
                            np.array_equal(left, right)
                            for left, right in zip(actual, expected)
                        )
                else:
                    for left in range(size):
                        for right in range(left, size):
                            rng = FixedRng(points=(left, right))
                            actual = permutation_pair(name)(first, second, rng)
                            if name == "pmx":
                                expected = _reference_pmx(first, second, left, right)
                            else:
                                expected = (
                                    _reference_ox_child(first, second, left, right),
                                    _reference_ox_child(second, first, left, right),
                                )
                            assert all(
                                np.array_equal(left_child, right_child)
                                for left_child, right_child in zip(actual, expected)
                            )


@pytest.mark.parametrize("size", (6, 8, 16, 32, 64))
def test_pair_operators_match_oracles_for_larger_random_parents(size: int):
    rng = np.random.default_rng(20270101 + size)
    for _ in range(3):
        first, second = rng.permutation(size), rng.permutation(size)
        for start in range(size):
            actual = cycle_pair(first, second, FixedRng(index=start))
            expected = _reference_cx(first, second, start)
            assert all(
                np.array_equal(left, right) for left, right in zip(actual, expected)
            )
        for left in range(size):
            for right in range(left, size):
                actual_pmx = pmx_pair(first, second, FixedRng(points=(left, right)))
                expected_pmx = _reference_pmx(first, second, left, right)
                assert all(
                    np.array_equal(actual, expected)
                    for actual, expected in zip(actual_pmx, expected_pmx)
                )

                actual_ox = ordered_pair(first, second, FixedRng(points=(left, right)))
                expected_ox = (
                    _reference_ox_child(first, second, left, right),
                    _reference_ox_child(second, first, left, right),
                )
                assert all(
                    np.array_equal(actual, expected)
                    for actual, expected in zip(actual_ox, expected_ox)
                )


@pytest.mark.parametrize("name", ("cx", "pmx", "ox"))
def test_seeded_numpy_rng_matches_independent_sampling_and_operator_oracle(name):
    parents_rng = np.random.default_rng(91)
    for size in (2, 3, 5, 8, 17, 32):
        first, second = parents_rng.permutation(size), parents_rng.permutation(size)
        for seed in range(20):
            actual_rng = np.random.default_rng(seed)
            oracle_rng = np.random.default_rng(seed)
            if name == "cx":
                start = int(oracle_rng.integers(size))
                actual = cycle_pair(first, second, actual_rng)
                expected = _reference_cx(first, second, start)
            else:
                left, right = sorted(
                    (int(oracle_rng.integers(size)), int(oracle_rng.integers(size)))
                )
                if name == "pmx":
                    actual = pmx_pair(first, second, actual_rng)
                    expected = _reference_pmx(first, second, left, right)
                else:
                    actual = ordered_pair(first, second, actual_rng)
                    expected = (
                        _reference_ox_child(first, second, left, right),
                        _reference_ox_child(second, first, left, right),
                    )
            assert all(
                np.array_equal(actual_child, expected_child)
                for actual_child, expected_child in zip(actual, expected)
            )


@pytest.mark.parametrize("operator", (pmx_pair, ordered_pair))
def test_equal_chips_endpoints_produce_a_one_element_segment(operator):
    first, second = _chips_parents()
    actual = operator(first, second, FixedRng(points=(4, 4)))
    expected = (
        (
            _reference_ox_child(first, second, 4, 4),
            _reference_ox_child(second, first, 4, 4),
        )
        if operator is ordered_pair
        else _reference_pmx(first, second, 4, 4)
    )
    assert all(np.array_equal(left, right) for left, right in zip(actual, expected))


@pytest.mark.parametrize("name", ("cx", "pmx", "ox"))
@pytest.mark.parametrize("size", range(1, 6))
def test_pair_operator_is_permutation_preserving_for_all_small_parent_pairs(
    name: str, size: int
):
    parents = tuple(
        np.asarray(item, dtype=np.int64) for item in itertools.permutations(range(size))
    )
    operator = permutation_pair(name)
    expected = list(range(size))

    for first in parents:
        for second in parents:
            rng = FixedRng(index=0, points=(0, max(0, size - 1)))
            original_first, original_second = first.copy(), second.copy()
            children = operator(first, second, rng)

            assert len(children) == 2
            assert all(sorted(child.tolist()) == expected for child in children)
            assert np.array_equal(first, original_first)
            assert np.array_equal(second, original_second)


def test_pair_operators_use_one_shared_random_region_or_cycle():
    first, second = _chips_parents()

    for operator in (cycle_pair, pmx_pair, ordered_pair):
        rng = FixedRng(index=3, points=(2, 5))
        operator(first, second, rng)
        if operator is not cycle_pair:
            assert rng.integer_calls == [len(first), len(first)]


@pytest.mark.parametrize("operator", (pmx_pair, ordered_pair))
def test_cut_sampling_matches_chips_independent_endpoint_contract(operator):
    first, second = _chips_parents()
    rng = FixedRng(points=(2, 4))

    operator(first, second, rng)

    assert rng.integer_calls == [len(first), len(first)]


def test_pymoo_adapter_emits_two_children_per_mating_pair():
    first, second = _chips_parents()
    rng = FixedRng(index=3, points=(2, 5))
    X = np.asarray([[first, second], [second, first]])

    result = PermutationCrossover(cycle_pair)._do(None, X, random_state=rng)

    assert result.shape == (2, 2, len(first))
    assert all(
        sorted(child.tolist()) == list(range(len(first)))
        for child in result.reshape(-1, len(first))
    )
