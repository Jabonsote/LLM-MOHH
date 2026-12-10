"""Contract tests for the independent SMS-EMOA adapter."""

import numpy as np
from pymoo.core.mutation import Mutation  # type: ignore[import-untyped]

from mohh.adapters.pymoo_crossover import PermutationCrossover
from mohh.moea import SMSEMOAConfig, smsemoa_adapter, smsemoa_registry
from mohh.operators.permutation import permutation_pair
from mohh.problems.mqap import MQAP


class NoMutation(Mutation):  # type: ignore[misc]
    def _do(self, problem, values, **kwargs):  # type: ignore[no-untyped-def]
        return values


def test_smsemoa_uses_common_result_contract():
    problem = MQAP(
        np.array([[0, 1], [1, 0]]),
        np.array([[[0, 1], [1, 0]], [[0, 2], [2, 0]]]),
    )
    adapter = smsemoa_adapter(
        SMSEMOAConfig(population_size=4, generations=1),
        PermutationCrossover(permutation_pair("ox")),
        NoMutation(),
    )
    result = adapter.run(problem, seed=4)
    assert result.status == "completed"
    assert result.front.shape[1] == 2


def test_smsemoa_records_budget_checkpoints() -> None:
    problem = MQAP(
        np.array([[0, 1], [1, 0]]),
        np.array([[[0, 1], [1, 0]], [[0, 2], [2, 0]]]),
    )
    adapter = smsemoa_adapter(
        SMSEMOAConfig(
            population_size=4,
            generations=2,
            evaluation_budgets=(4, 8, 100),
        ),
        PermutationCrossover(permutation_pair("ox")),
        NoMutation(),
    )
    result = adapter.run(problem, seed=4)

    assert [item.requested_evaluations for item in result.checkpoints] == [4, 8, 100]
    assert [item.captured for item in result.checkpoints] == [True, True, False]


def test_smsemoa_registry_isolated():
    assert smsemoa_registry().names() == ("smsemoa",)
