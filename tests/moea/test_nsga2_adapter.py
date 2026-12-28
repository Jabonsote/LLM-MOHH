"""Contract and capability tests for the generic NSGA-II adapter."""

import numpy as np
import pytest
from pymoo.core.mutation import Mutation  # type: ignore[import-untyped]

from mohh.adapters.pymoo_crossover import PermutationCrossover
from mohh.moea import (
    MoeaCapabilities,
    MoeaRegistration,
    MoeaRegistry,
    NSGA2Config,
    nsga2_adapter,
    nsga2_registry,
)
from mohh.operators.registry import permutation_pair
from mohh.problems.mqap import MQAP


class NoMutation(Mutation):  # type: ignore[misc]
    def _do(self, problem, values, **kwargs):  # type: ignore[no-untyped-def]
        return values


def mqap() -> MQAP:
    return MQAP(
        np.array([[0, 2, 4], [2, 0, 3], [4, 3, 0]]),
        np.array(
            [
                [[0, 1, 3], [1, 0, 2], [3, 2, 0]],
                [[0, 3, 1], [3, 0, 2], [1, 2, 0]],
            ]
        ),
    )


def test_nsga2_uses_generic_adapter_and_common_result() -> None:
    adapter = nsga2_adapter(
        NSGA2Config(population_size=6, generations=2),
        PermutationCrossover(permutation_pair("cx")),
        NoMutation(),
    )
    result = adapter.run(mqap(), seed=42)
    assert result.status == "completed"
    assert result.requested_generations == 2
    assert result.completed_generations == 2
    assert 0 < result.population_size <= 6
    assert result.front.shape[1] == 2
    assert all(sorted(solution.tolist()) == [0, 1, 2] for solution in result.solutions)


def test_nsga2_batch_mqap_evaluation_matches_elementwise_result() -> None:
    config = NSGA2Config(population_size=6, generations=3)
    batch = nsga2_adapter(
        config,
        PermutationCrossover(permutation_pair("cx")),
        NoMutation(),
    )
    elementwise = nsga2_adapter(
        config,
        PermutationCrossover(permutation_pair("cx")),
        NoMutation(),
    )
    elementwise.batch_evaluation = False

    expected = elementwise.run(mqap(), seed=91)
    actual = batch.run(mqap(), seed=91)

    np.testing.assert_array_equal(
        actual.initial_population, expected.initial_population
    )
    np.testing.assert_array_equal(
        actual.initial_objectives, expected.initial_objectives
    )
    np.testing.assert_array_equal(actual.solutions, expected.solutions)
    np.testing.assert_array_equal(actual.front, expected.front)
    assert actual.evaluations == expected.evaluations


def test_nsga2_records_budget_checkpoints() -> None:
    adapter = nsga2_adapter(
        NSGA2Config(
            population_size=6,
            generations=2,
            evaluation_budgets=(6, 12, 100),
        ),
        PermutationCrossover(permutation_pair("cx")),
        NoMutation(),
    )
    result = adapter.run(mqap(), seed=42)

    assert [item.requested_evaluations for item in result.checkpoints] == [6, 12, 100]
    assert [item.captured for item in result.checkpoints] == [True, True, False]


def test_nsga2_registry_is_isolated_and_explicit() -> None:
    registry = nsga2_registry()
    assert registry.names() == ("nsga2",)
    assert registry.capabilities("nsga2").representations == ("permutation",)
    adapter = registry.build(
        "nsga2",
        NSGA2Config(population_size=6, generations=1),
        PermutationCrossover(permutation_pair("ox")),
        NoMutation(),
    )
    assert adapter.run(mqap(), seed=3).status == "completed"


def test_registry_rejects_duplicates_and_unknown_algorithms() -> None:
    registry = nsga2_registry()
    with pytest.raises(ValueError, match="already registered"):
        registry.register(
            MoeaRegistration("nsga2", registry.capabilities("nsga2"), nsga2_adapter)
        )
    with pytest.raises(ValueError, match="unknown MOEA"):
        registry.capabilities("missing")


def test_registry_validates_registration_contract() -> None:
    capabilities = MoeaCapabilities("custom", ("permutation",), 2)
    with pytest.raises(ValueError, match="name"):
        MoeaRegistry().register(MoeaRegistration("", capabilities, nsga2_adapter))
    with pytest.raises(TypeError, match="callable"):
        MoeaRegistry().register(MoeaRegistration("bad", capabilities, object()))


def test_nsga2_rejects_unsupported_representation() -> None:
    class BinaryProblem:
        n_var = 3
        n_obj = 2
        representation = "binary"

        def evaluate(self, solution):
            return np.array([1, 1], dtype=np.int64)

    adapter = nsga2_adapter(
        NSGA2Config(population_size=4, generations=1),
        PermutationCrossover(permutation_pair("cx")),
        NoMutation(),
    )
    with pytest.raises(ValueError, match="representation"):
        adapter.run(BinaryProblem(), seed=1)
