"""Tests for the central, non-global MOEA composition registry."""

import numpy as np

from mohh.adapters.pymoo_crossover import PermutationCrossover
from mohh.moea import MoeadRunConfig, default_moea_registry
from mohh.moea.mutation import NoMutation
from mohh.operators.permutation import permutation_pair
from mohh.problems.mqap import MQAP


def test_default_registry_composes_independent_adapters():
    registry = default_moea_registry()
    assert registry.names() == ("moead", "nsga2", "smsemoa")
    assert registry.capabilities("moead").name == "moead"
    assert registry.capabilities("nsga2").name == "nsga2"
    assert registry.capabilities("smsemoa").name == "smsemoa"


def test_default_registry_builds_and_runs_moead():
    problem = MQAP(
        np.array([[0, 1], [1, 0]]),
        np.array([[[0, 1], [1, 0]], [[0, 2], [2, 0]]]),
    )
    registry = default_moea_registry()
    adapter = registry.build(
        "moead",
        MoeadRunConfig(partitions=1, neighbors=2, generations=1),
        PermutationCrossover(permutation_pair("cx")),
        NoMutation(),
    )
    assert adapter.run(problem, seed=4).status == "completed"


def test_default_registry_runs_all_registered_permutation_moeas():
    problem = MQAP(
        np.array([[0, 1], [1, 0]]),
        np.array([[[0, 1], [1, 0]], [[0, 2], [2, 0]]]),
    )
    registry = default_moea_registry()
    for name in ("nsga2", "smsemoa"):
        adapter = registry.build(
            name,
            MoeadRunConfig(partitions=1, neighbors=2, generations=1),
            PermutationCrossover(permutation_pair("ox")),
            NoMutation(),
        )
        assert adapter.run(problem, seed=4).status == "completed"
