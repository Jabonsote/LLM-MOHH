"""Tests for the common execution contract around MOEA/D."""

import numpy as np

from mohh.adapters.pymoo_crossover import PermutationCrossover
from mohh.moea import MoeadContractAdapter, MoeadRunConfig
from mohh.moea.mutation import NoMutation
from mohh.operators.permutation import permutation_pair
from mohh.problems.mqap import MQAP


def test_moead_contract_adapter_returns_common_result():
    problem = MQAP(
        np.array([[0, 1], [1, 0]]),
        np.array([[[0, 1], [1, 0]], [[0, 2], [2, 0]]]),
    )
    adapter = MoeadContractAdapter(
        MoeadRunConfig(partitions=1, neighbors=2, generations=1),
        PermutationCrossover(permutation_pair("cx")),
        NoMutation(),
    )
    result = adapter.run(problem, seed=5)
    assert result.status == "completed"
    assert result.completed_generations == 1
