"""Contract tests for the independent MOEA/D adapter."""

import numpy as np
import pytest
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
    assert result.requested_generations == 3
    assert result.completed_generations == 3
    assert result.population_size == 4
    assert result.initial_population.shape == (4, 3)
    assert result.initial_objectives.shape == (4, 2)
    assert result.adapter_setup_ns >= 0
    assert result.pymoo_run_ns >= 0
    assert not result.initial_population.flags.writeable
    assert not result.initial_objectives.flags.writeable
    assert result.front.shape[1] == 2
    assert all(sorted(solution.tolist()) == [0, 1, 2] for solution in result.solutions)


def test_moead_captures_multiple_evaluation_budgets_in_one_run():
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
    ).run(
        PymooMQAP(domain),
        MoeadConfig(
            partitions=1,
            neighbors=2,
            generations=3,
            evaluation_budgets=(1, 2, 3, 4, 6, 20),
        ),
        seed=42,
    )

    assert [item.requested_evaluations for item in result.checkpoints] == [
        1,
        2,
        3,
        4,
        6,
        20,
    ]
    assert all(item.captured for item in result.checkpoints[:5])
    assert not result.checkpoints[-1].captured
    assert result.checkpoints[0].generation == result.checkpoints[1].generation
    assert np.array_equal(result.checkpoints[0].front, result.checkpoints[1].front)
    assert np.array_equal(result.checkpoints[1].front, result.checkpoints[2].front)
    assert [item.actual_evaluations for item in result.checkpoints[:5]] == [
        2,
        2,
        2,
        4,
        6,
    ]
    assert result.checkpoints[-1].front is None


def test_checkpoint_observer_does_not_change_moea_trajectory():
    domain = PymooMQAP(
        MQAP(
            np.array([[0, 1], [1, 0]]),
            np.array([[[0, 1], [1, 0]], [[0, 2], [2, 0]]]),
        )
    )
    adapter = MoeadAdapter(PermutationCrossover(permutation_pair("cx")), NoMutation())
    baseline = adapter.run(
        domain, MoeadConfig(partitions=1, neighbors=2, generations=3), seed=91
    )
    observed = adapter.run(
        domain,
        MoeadConfig(
            partitions=1,
            neighbors=2,
            generations=3,
            evaluation_budgets=(2, 4, 6),
        ),
        seed=91,
    )

    assert np.array_equal(baseline.front, observed.front)
    assert np.array_equal(baseline.solutions, observed.solutions)
    assert baseline.evaluations == observed.evaluations


def test_moead_accepts_three_objectives_with_general_reference_count():
    domain = MQAP(
        np.array([[0, 2, 4], [2, 0, 3], [4, 3, 0]]),
        np.array(
            [
                [[0, 1, 3], [1, 0, 2], [3, 2, 0]],
                [[0, 3, 1], [3, 0, 2], [1, 2, 0]],
                [[0, 2, 4], [2, 0, 1], [4, 1, 0]],
            ]
        ),
    )
    result = MoeadAdapter(
        PermutationCrossover(permutation_pair("cx")), NoMutation()
    ).run(
        PymooMQAP(domain),
        MoeadConfig(partitions=3, neighbors=5, generations=1),
        seed=7,
    )
    assert result.front.shape[1] == 3
    assert result.population_size == 10
    assert result.completed_generations == 1


def test_moea_result_arrays_are_read_only_copies():
    result = MoeadAdapter(
        PermutationCrossover(permutation_pair("cx")), NoMutation()
    ).run(
        PymooMQAP(
            MQAP(
                np.array([[0, 1], [1, 0]]),
                np.array([[[0, 1], [1, 0]], [[0, 2], [2, 0]]]),
            )
        ),
        MoeadConfig(partitions=1, neighbors=2, generations=1),
        seed=3,
    )
    with np.testing.assert_raises(ValueError):
        result.front[0, 0] = 99


@pytest.mark.parametrize("field", ("partitions", "neighbors", "generations"))
def test_moead_config_rejects_boolean_values(field):
    values = {"partitions": 1, "neighbors": 2, "generations": 1}
    values[field] = True
    with pytest.raises(ValueError, match="integers"):
        MoeadConfig(**values)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("partitions", 0, "partitions must be positive"),
        ("neighbors", 1, "neighbors must be at least 2"),
        ("generations", 0, "generations must be positive"),
    ],
)
def test_moead_config_rejects_nonpositive_values(field, value, message):
    settings = {"partitions": 1, "neighbors": 2, "generations": 1}
    settings[field] = value
    with pytest.raises(ValueError, match=message):
        MoeadConfig(**settings)


def test_moead_rejects_neighbors_above_effective_three_objective_population():
    domain = MQAP(
        np.zeros((3, 3), dtype=int),
        np.zeros((3, 3, 3), dtype=int),
    )
    adapter = MoeadAdapter(PermutationCrossover(permutation_pair("cx")), NoMutation())
    with pytest.raises(ValueError, match=r"reference directions \(3\)"):
        adapter.run(
            PymooMQAP(domain),
            MoeadConfig(partitions=1, neighbors=4, generations=1),
            seed=42,
        )


@pytest.mark.parametrize("seed", [-1, 1.0, True])
def test_moead_rejects_ambiguous_seed(seed):
    with pytest.raises(ValueError, match="non-negative integer"):
        MoeadAdapter(PermutationCrossover(permutation_pair("cx")), NoMutation()).run(
            PymooMQAP(
                MQAP(
                    np.array([[0, 1], [1, 0]]),
                    np.array([[[0, 1], [1, 0]], [[0, 2], [2, 0]]]),
                )
            ),
            MoeadConfig(partitions=1, neighbors=2, generations=1),
            seed=seed,
        )
