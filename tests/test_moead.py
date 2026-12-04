"""Contract tests for the independent MOEA/D adapter."""

import numpy as np
from pymoo.core.mutation import Mutation  # type: ignore[import-untyped]

from mohh.adapters.pymoo_crossover import PermutationCrossover
from mohh.adapters.pymoo_problem import PymooMQAP
from mohh.moea import MoeadAdapter, MoeadConfig
from mohh.operators.permutation import permutation_pair
from mohh.problems.mqap import MQAP


class NoMutation(Mutation):  # type: ignore[misc]
    def _do(self, problem, values, **kwargs):  # type: ignore[no-untyped-def]
        return values


def test_moead_adapter_returns_typed_scientific_result():
    domain = MQAP(
        np.array([[0, 2, 4], [2, 0, 3], [4, 3, 0]]),
        np.array(
            [
                [[0, 1, 3], [1, 0, 2], [3, 2, 0]],
                [[0, 3, 1], [3, 0, 2], [1, 2, 0]],
            ]
        ),
    )
    result = MoeadAdapter(
        PermutationCrossover(permutation_pair("cx")), NoMutation()
    ).run(PymooMQAP(domain), MoeadConfig(), seed=42)
    assert result.status == "completed"
    assert result.evaluations > 0
    assert result.generations == 4  # pymoo counts the initialized generation
    assert result.front.shape[1] == 2
    assert all(sorted(solution.tolist()) == [0, 1, 2] for solution in result.solutions)
