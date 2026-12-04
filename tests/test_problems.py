"""Independent mathematical and pymoo-adapter contract tests."""

from itertools import permutations

import numpy as np
import pytest

from mohh.adapters.pymoo_problem import PymooMQAP, PymooProblem
from mohh.problems.mqap import MQAP


def test_three_facility_objective_is_defined_for_all_permutations():
    distance = np.array([[0, 1, 4], [1, 0, 2], [4, 2, 0]])
    flows = np.array(
        [
            [[0, 2, 1], [2, 0, 3], [1, 3, 0]],
            [[0, 1, 4], [1, 0, 2], [4, 2, 0]],
        ]
    )
    problem = MQAP(distance, flows)
    assert problem.representation == "permutation"
    values = [
        problem.evaluate(np.array(candidate)).tolist()
        for candidate in permutations(range(3))
    ]
    assert len(values) == 6
    assert all(len(objectives) == 2 for objectives in values)
    assert values[0] == [24, 42]


def test_pymoo_adapter_delegates_to_domain_problem():
    domain = MQAP(np.eye(3, dtype=int), np.ones((2, 3, 3), dtype=int))
    adapter = PymooMQAP(domain)
    assert adapter.n_var == domain.n_var
    assert adapter.n_obj == domain.n_obj
    assert adapter.evaluate(np.array([2, 0, 1])).tolist() == [3, 3]


class SyntheticPermutationProblem:
    n_var = 3
    n_obj = 2
    representation = "permutation"

    def evaluate(self, solution):
        values = np.asarray(solution)
        return np.array([int(values[0]), int(values[-1])], dtype=np.int64)


class BoundedContinuousProblem:
    n_var = 2
    n_obj = 2
    representation = "real"
    lower_bounds = np.array([-1.0, -2.0])
    upper_bounds = np.array([1.0, 2.0])

    def evaluate(self, solution):
        values = np.asarray(solution, dtype=float)
        return np.array([values[0] ** 2, values[1] ** 2])


def test_generic_adapter_accepts_second_problem_without_changes():
    adapter = PymooProblem(SyntheticPermutationProblem())
    assert adapter.n_var == 3
    assert adapter.n_obj == 2
    assert adapter.evaluate(np.array([2, 1, 0])).tolist() == [2, 0]


def test_generic_adapter_accepts_optional_continuous_bounds():
    adapter = PymooProblem(BoundedContinuousProblem())
    assert adapter.xl.tolist() == [-1.0, -2.0]
    assert adapter.xu.tolist() == [1.0, 2.0]
    assert adapter.evaluate(np.array([0.5, -1.0])).tolist() == [0.25, 1.0]


def test_generic_adapter_requires_explicit_representation():
    class UnlabeledProblem:
        n_var = 2
        n_obj = 2

        def evaluate(self, solution):
            return np.asarray(solution)

    with pytest.raises(ValueError, match="representation"):
        PymooProblem(UnlabeledProblem())


@pytest.mark.parametrize("field", ["n_var", "n_obj"])
def test_generic_adapter_rejects_invalid_dimensions(field):
    problem = SyntheticPermutationProblem()
    setattr(problem, field, 0)
    with pytest.raises(ValueError, match="count"):
        PymooProblem(problem)
