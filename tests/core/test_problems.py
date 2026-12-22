"""Independent mathematical and pymoo-adapter contract tests."""

from itertools import permutations

import numpy as np
import pytest

from mohh.adapters.pymoo_problem import PymooMQAP, PymooProblem
from mohh.problems.mqap import MQAP, _integer_array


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


def test_mqap_content_identity_tracks_effective_instance_arrays():
    distance = np.array([[0, 1], [1, 0]])
    flows = np.array([[[0, 1], [1, 0]], [[0, 2], [2, 0]]])
    first = MQAP(distance, flows)
    equivalent = MQAP(distance.copy(), flows.copy())
    changed = MQAP(distance, flows * 2)

    assert first.content_sha256 == equivalent.content_sha256
    assert first.content_sha256 != changed.content_sha256


def test_integer_ndarray_validation_does_not_materialize_an_object_copy():
    values = np.arange(16, dtype=np.int64)

    assert _integer_array(values, "distance") is values


def test_pymoo_adapter_delegates_to_domain_problem():
    domain = MQAP(np.eye(3, dtype=int), np.ones((2, 3, 3), dtype=int))
    adapter = PymooMQAP(domain)
    assert adapter.n_var == domain.n_var
    assert adapter.n_obj == domain.n_obj
    assert adapter.evaluate(np.array([2, 0, 1])).tolist() == [3, 3]


@pytest.mark.parametrize("field", ["distance", "flows"])
def test_mqap_rejects_booleans_mixed_into_integer_matrices(field):
    distance = [[0, 1], [1, 0]]
    flows = [[[0, 1], [1, 0]], [[0, 2], [2, 0]]]
    target = distance if field == "distance" else flows[0]
    target[0][0] = True

    with pytest.raises(ValueError, match=f"{field} must contain integers"):
        MQAP(distance, flows)


@pytest.mark.parametrize("field", ["distance", "flows"])
def test_mqap_rejects_unsigned_values_outside_int64(field):
    distance = np.eye(2, dtype=np.uint64)
    flows = np.ones((2, 2, 2), dtype=np.uint64)
    target = distance if field == "distance" else flows
    target.flat[0] = 2**63

    with pytest.raises(ValueError, match=f"{field} must contain integers"):
        MQAP(distance, flows)


def test_mqap_rejects_dimensions_whose_objectives_may_overflow_int64():
    distance = np.full((2, 2), 2**31, dtype=np.int64)
    flows = np.full((2, 2, 2), 2**31, dtype=np.int64)

    with pytest.raises(ValueError, match="may overflow"):
        MQAP(distance, flows)


def test_mqap_rejects_unsigned_solution_before_int64_cast():
    domain = MQAP(np.eye(2, dtype=int), np.ones((2, 2, 2), dtype=int))

    with pytest.raises(ValueError, match="permutation"):
        domain.evaluate(np.array([2**63, 1], dtype=np.uint64))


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
