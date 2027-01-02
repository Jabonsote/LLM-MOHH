"""Mathematical/property tests, not historical-protocol characterization."""

import numpy as np
import pytest

from mohh.adapters.pymoo_crossover import PermutationCrossover
from mohh.operators.permutation import (
    cycle_child,
    ordered_child,
    pmx_child,
)
from mohh.operators.registry import available_operators, permutation_pair
from mohh.problems.mqap import MQAP


def test_mqap_manual_cost():
    problem = MQAP(
        np.array([[0, 2], [3, 0]]),
        np.array([[[0, 4], [5, 0]], [[0, 1], [2, 0]]]),
    )
    assert problem.evaluate(np.array([0, 1])).tolist() == [23, 8]
    assert problem.evaluate(np.array([1, 0])).tolist() == [22, 7]


def test_mqap_rejects_invalid_permutation():
    problem = MQAP(np.eye(2, dtype=int), np.ones((2, 2, 2), dtype=int))
    with pytest.raises(ValueError, match="permutation"):
        problem.evaluate(np.array([0, 0]))
    with pytest.raises(ValueError, match="integer permutation"):
        problem.evaluate(np.array([0.2, 1.0]))


def test_mqap_rejects_fractional_matrices():
    with pytest.raises(ValueError, match="integers"):
        MQAP(np.array([[0.0, 1.5], [1.5, 0.0]]), np.ones((2, 2, 2), dtype=int))


def test_crossovers_preserve_permutation_and_inputs():
    rng = np.random.default_rng(42)
    for size in range(2, 12):
        for _ in range(20):
            first, second = rng.permutation(size), rng.permutation(size)
            original_first, original_second = first.copy(), second.copy()
            children = [cycle_child(first, second), pmx_child(first, second, 1, size)]
            assert all(
                sorted(child.tolist()) == list(range(size)) for child in children
            )
            assert np.array_equal(first, original_first)
            assert np.array_equal(second, original_second)


def test_pmx_preserves_selected_segment_for_all_intervals():
    first = np.array([0, 1, 2, 3, 4])
    second = np.array([3, 4, 1, 0, 2])
    for left in range(len(first)):
        for right in range(left + 1, len(first) + 1):
            child = pmx_child(first, second, left, right)
            assert child[left:right].tolist() == first[left:right].tolist()
            assert sorted(child.tolist()) == list(range(len(first)))


def test_order_crossover_preserves_permutation_and_parents():
    first = np.array([0, 1, 2, 3, 4])
    second = np.array([4, 3, 2, 1, 0])
    original = first.copy(), second.copy()
    child = ordered_child(first, second, np.random.default_rng(42))
    assert sorted(child.tolist()) == list(range(5))
    assert np.array_equal(first, original[0])
    assert np.array_equal(second, original[1])


def test_crossovers_reject_invalid_parent_permutations():
    first = np.array([0, 0, 1])
    second = np.array([0, 1, 2])
    with pytest.raises(ValueError, match="permutations"):
        cycle_child(first, second)
    with pytest.raises(ValueError, match="permutations"):
        pmx_child(first, second, 0, 2)
    with pytest.raises(ValueError, match="permutations"):
        ordered_child(first, second, np.random.default_rng(42))
    with pytest.raises(ValueError, match="nonempty"):
        cycle_child(first.astype(float), second.astype(float))


def test_pmx_rejects_invalid_cut_interval():
    parents = np.array([0, 1, 2]), np.array([2, 1, 0])
    with pytest.raises(ValueError, match="valid interval"):
        pmx_child(*parents, 2, 1)


def test_operator_registry_is_the_configuration_source_of_truth():
    assert available_operators() == ("cx", "pmx", "ox", "uobx", "pbx", "ppx")


def test_permutation_crossover_rejects_non_callable_operator():
    with pytest.raises(TypeError, match="callable"):
        PermutationCrossover(object())


def test_pmx_adapter_consumes_one_cut_pair_per_parent_pair():
    first = np.array([0, 1, 2, 3, 4])
    second = np.array([4, 3, 2, 1, 0])
    crossover = PermutationCrossover(permutation_pair("pmx"))

    class CountingRng:
        calls = 0

        def integers(self, _high):
            self.calls += 1
            return (1, 4)[self.calls - 1]

    rng = CountingRng()
    result = crossover._do(None, np.array([[first], [second]]), random_state=rng)
    assert rng.calls == 2
    # Chips convention: one shared inclusive segment; child 1 keeps second's segment.
    assert result[:, 0, :].tolist() == [[4, 3, 2, 1, 0], [0, 1, 2, 3, 4]]


def test_permutation_crossover_vectorizes_batched_children():
    first = np.array([0, 1, 2, 3])
    second = np.array([3, 2, 1, 0])

    class BatchOperator:
        def __call__(self, *_args):
            raise AssertionError("the scalar crossover path must not be used")

        def cross_batch(self, parents, _rng):
            return tuple((left.copy(), right.copy()) for left, right in parents)

    result = PermutationCrossover(BatchOperator())._do(
        None,
        np.array([[first, second], [second, first]]),
        random_state=None,
    )

    assert result.shape == (2, 2, 4)
    assert result.tolist() == [
        [[0, 1, 2, 3], [3, 2, 1, 0]],
        [[3, 2, 1, 0], [0, 1, 2, 3]],
    ]
