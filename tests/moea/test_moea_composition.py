"""Tests for the central, non-global MOEA composition registry."""

import numpy as np
import pytest
from pymoo.operators.sampling.rnd import PermutationRandomSampling

from mohh.adapters.pymoo_crossover import PermutationCrossover
from mohh.moea import (
    MoeadRunConfig,
    NSGA3Config,
    ParallelMoeadRunConfig,
    RVEARunConfig,
    default_moea_registry,
)
from mohh.moea.mutation import NoMutation
from mohh.moea.pymoo_adapter import MoeaCapabilities, PymooRunConfig
from mohh.moea.registry import MoeaRegistration, MoeaRegistry
from mohh.operators.registry import permutation_pair
from mohh.problems.mqap import MQAP


def test_default_registry_composes_independent_adapters():
    registry = default_moea_registry()
    assert registry.names() == (
        "moead",
        "parallel_moead",
        "nsga2",
        "agemoea2",
        "nsga3",
        "smsemoa",
        "rvea",
    )
    assert registry.capabilities("moead").name == "moead"
    assert registry.capabilities("parallel_moead").name == "parallel_moead"
    assert registry.capabilities("nsga2").name == "nsga2"
    assert registry.capabilities("nsga3").name == "nsga3"
    assert registry.capabilities("smsemoa").name == "smsemoa"
    assert registry.capabilities("smsemoa").name == "smsemoa"
    assert registry.capabilities("rvea").name == "rvea"
    assert all(
        registry.capabilities(name).supports_checkpoints for name in registry.names()
    )


def test_pymoo_config_normalizes_json_budget_lists():
    config = PymooRunConfig(evaluation_budgets=[10, 20])

    assert config.evaluation_budgets == (10, 20)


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


def test_parallel_moead_uses_the_same_profile_and_batch_size():
    problem = MQAP(
        np.array([[0, 1], [1, 0]]),
        np.array([[[0, 1], [1, 0]], [[0, 2], [2, 0]]]),
    )
    adapter = default_moea_registry().build(
        "parallel_moead",
        ParallelMoeadRunConfig(population_size=4, neighbors=2, generations=1),
        PermutationCrossover(permutation_pair("cx")),
        NoMutation(),
    )
    result = adapter.run(problem, seed=4)
    assert result.status == "completed"
    assert result.population_size == 4


@pytest.mark.parametrize(
    ("name", "config_factory", "expected_mutation_probability"),
    [
        (
            "nsga3",
            lambda: NSGA3Config(
                reference_directions=((0.5, 0.5), (0.25, 0.75), (0.75, 0.25)),
                population_size=3,
                generations=1,
            ),
            NoMutation().prob,
        ),
        (
            "rvea",
            lambda: RVEARunConfig(
                reference_directions=((0.5, 0.5), (0.25, 0.75), (0.75, 0.25)),
                population_size=3,
                generations=1,
            ),
            NoMutation().prob,
        ),
    ],
)
def test_default_registry_runs_new_final_evaluators_with_final_variation(
    name, config_factory, expected_mutation_probability
):
    problem = MQAP(
        np.array([[0, 1], [1, 0]]),
        np.array([[[0, 1], [1, 0]], [[0, 2], [2, 0]]]),
    )
    adapter = default_moea_registry().build(
        name,
        config_factory(),
        PermutationCrossover(permutation_pair("ox"), prob=1.0),
        NoMutation(),
        PermutationRandomSampling(),
    )
    result = adapter.run(problem, seed=4)

    assert result.status == "completed"
    assert result.front.shape[0] > 0
    assert np.isfinite(result.front).all()


def test_default_registry_runs_all_registered_permutation_moeas():
    problem = MQAP(
        np.array([[0, 1], [1, 0]]),
        np.array([[[0, 1], [1, 0]], [[0, 2], [2, 0]]]),
    )
    registry = default_moea_registry()
    for name in ("nsga2", "smsemoa"):
        adapter = registry.build(
            name,
            PymooRunConfig(population_size=4, generations=1),
            PermutationCrossover(permutation_pair("ox")),
            NoMutation(),
        )
        assert adapter.run(problem, seed=4).status == "completed"


@pytest.mark.parametrize("name", ("nsga2", "smsemoa", "moead"))
def test_registered_moeas_capture_requested_budgets(name):
    problem = MQAP(
        np.array([[0, 1], [1, 0]]),
        np.array([[[0, 1], [1, 0]], [[0, 2], [2, 0]]]),
    )
    budgets = (2, 4, 100) if name == "moead" else (4, 8, 100)
    parameters = (
        {
            "partitions": 1,
            "neighbors": 2,
            "generations": 2,
            "evaluation_budgets": budgets,
        }
        if name == "moead"
        else {
            "population_size": 4,
            "generations": 2,
            "evaluation_budgets": budgets,
        }
    )
    adapter = default_moea_registry().build_from_parameters(
        name,
        parameters,
        PermutationCrossover(permutation_pair("ox")),
        NoMutation(),
    )

    result = adapter.run(problem, seed=4)
    baseline_parameters = dict(parameters)
    baseline_parameters.pop("evaluation_budgets")
    baseline = (
        default_moea_registry()
        .build_from_parameters(
            name,
            baseline_parameters,
            PermutationCrossover(permutation_pair("ox")),
            NoMutation(),
        )
        .run(problem, seed=4)
    )

    assert [item.requested_evaluations for item in result.checkpoints] == list(budgets)
    assert result.checkpoints[0].captured
    assert result.checkpoints[1].captured
    assert not result.checkpoints[2].captured
    assert result.checkpoints[0].front.shape[1] == problem.n_obj
    if name == "moead":
        assert [item.actual_evaluations for item in result.checkpoints[:2]] == [2, 4]
    else:
        assert all(
            item.actual_evaluations < item.requested_evaluations
            for item in result.checkpoints[:2]
        )
    assert np.array_equal(result.front, baseline.front)
    assert np.array_equal(result.solutions, baseline.solutions)
    assert result.evaluations == baseline.evaluations


def test_registry_rejects_checkpoints_for_adapter_without_declared_support():
    registry = MoeaRegistry().register_pymoo(
        "external-nsga2",
        MoeaCapabilities("external-nsga2", ("permutation",)),
        lambda *_: None,
    )

    with pytest.raises(ValueError, match="does not support evaluation checkpoints"):
        registry.build_from_parameters(
            "external-nsga2",
            {"evaluation_budgets": (10,)},
            PermutationCrossover(permutation_pair("cx")),
            NoMutation(),
            sampling=object(),
        )


def test_registry_registers_external_pymoo_algorithm_without_core_changes():
    from pymoo.algorithms.moo.nsga2 import NSGA2  # type: ignore[import-untyped]
    from pymoo.operators.sampling.rnd import PermutationRandomSampling  # type: ignore[import-untyped]

    def factory(config, sampling, crossover, mutation):
        return NSGA2(
            pop_size=config.population_size,
            sampling=sampling,
            crossover=crossover,
            mutation=mutation,
            eliminate_duplicates=config.eliminate_duplicates,
        )

    registry = MoeaRegistry().register_pymoo(
        "external-nsga2",
        MoeaCapabilities("external-nsga2", ("permutation",)),
        factory,
    )
    problem = MQAP(
        np.array([[0, 1], [1, 0]]),
        np.array([[[0, 1], [1, 0]], [[0, 2], [2, 0]]]),
    )
    adapter = registry.build(
        "external-nsga2",
        PymooRunConfig(population_size=4, generations=1),
        PermutationCrossover(permutation_pair("cx")),
        NoMutation(),
        PermutationRandomSampling(),
    )
    assert adapter.run(problem, seed=4).status == "completed"


def test_registry_rejects_incompatible_registration_metadata():
    capabilities = MoeaCapabilities("other", ("permutation",))
    with pytest.raises(ValueError, match="match capability name"):
        MoeaRegistry().register(
            MoeaRegistration("custom", capabilities, lambda *_: None)
        )


def test_registry_validates_config_type_before_building():
    registry = default_moea_registry()
    with pytest.raises(TypeError, match="MoeadRunConfig"):
        registry.build(
            "moead",
            PymooRunConfig(generations=1),
            PermutationCrossover(permutation_pair("cx")),
            NoMutation(),
        )


def test_registry_rejects_conflicting_moead_cardinality_parameters():
    with pytest.raises(ValueError, match="either partitions or population_size"):
        default_moea_registry().build_from_parameters(
            "moead",
            {"population_size": 99, "partitions": 3, "neighbors": 2},
            PermutationCrossover(permutation_pair("cx")),
            NoMutation(),
        )


def test_registry_rejects_non_callable_pymoo_factory():
    with pytest.raises(TypeError, match="factory must be callable"):
        MoeaRegistry().register_pymoo(
            "invalid",
            MoeaCapabilities("invalid", ("permutation",)),
            object(),
        )


def test_registry_rejects_whitespace_names():
    capabilities = MoeaCapabilities("valid", ("permutation",))
    with pytest.raises(ValueError, match="name"):
        MoeaRegistry().register(MoeaRegistration(" ", capabilities, lambda *_: None))
