"""Tests for the central, non-global MOEA composition registry."""

import numpy as np
import pytest

from mohh.adapters.pymoo_crossover import PermutationCrossover
from mohh.moea import MoeadRunConfig, default_moea_registry
from mohh.moea.mutation import NoMutation
from mohh.moea.pymoo_adapter import MoeaCapabilities, PymooRunConfig
from mohh.moea.registry import MoeaRegistration, MoeaRegistry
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
            PymooRunConfig(population_size=4, generations=1),
            PermutationCrossover(permutation_pair("ox")),
            NoMutation(),
        )
        assert adapter.run(problem, seed=4).status == "completed"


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


def test_registry_rejects_population_size_for_moead_configuration():
    with pytest.raises(ValueError, match="derived from reference directions"):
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
