"""Independent mathematical and pymoo-adapter contract tests."""

from itertools import permutations

import numpy as np

from mohh.adapters.pymoo_problem import PymooMQAP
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
