"""Verify the experiment use case accepts injected problem and MOEA."""

import numpy as np
import pytest

from mohh.adapters.pymoo_crossover import PermutationCrossover
from mohh.adapters.pymoo_problem import PymooProblem
from mohh.configuration.models import ComponentConfig, ExperimentConfig
from mohh.data.datasets import build_manifest
from mohh.experiments.classical import (
    run_configured_experiment,
    run_configured_instance,
    run_experiment,
    run_problem,
)
from mohh.moea import MoeadContractAdapter, MoeadRunConfig, build_moea
from mohh.moea.mutation import NoMutation
from mohh.operators.permutation import permutation_pair
from mohh.problems.mqap import MQAP


def test_experiment_boundary_accepts_injected_components():
    problem = MQAP(
        np.array([[0, 1], [1, 0]]),
        np.array([[[0, 1], [1, 0]], [[0, 2], [2, 0]]]),
    )
    algorithm = MoeadContractAdapter(
        MoeadRunConfig(partitions=1, neighbors=2, generations=1),
        PermutationCrossover(permutation_pair("cx")),
        NoMutation(),
    )
    result = run_problem(PymooProblem(problem), algorithm, seed=2)
    assert result.status == "completed"
    assert (
        run_experiment(PymooProblem(problem), algorithm, seed=2).status == "completed"
    )


@pytest.mark.parametrize("seed", [-1, 1.0, True])
def test_experiment_boundary_rejects_ambiguous_seed(seed):
    with pytest.raises(ValueError, match="non-negative integer"):
        run_problem(object(), object(), seed=seed)


def test_build_moea_resolves_component_configs_without_algorithm_conditions():
    problem = MQAP(
        np.array([[0, 1], [1, 0]]),
        np.array([[[0, 1], [1, 0]], [[0, 2], [2, 0]]]),
    )
    algorithm = build_moea(
        ComponentConfig("ox"),
        ComponentConfig("nsga2", {"population_size": 6, "generations": 1}),
    )
    result = run_experiment(PymooProblem(problem), algorithm, seed=4)
    assert result.status == "completed"
    assert result.requested_generations == 1


def test_configured_experiment_resolves_budget_and_components():
    problem = MQAP(
        np.array([[0, 1], [1, 0]]),
        np.array([[[0, 1], [1, 0]], [[0, 2], [2, 0]]]),
    )
    config = ExperimentConfig.from_mapping(
        {
            "problem": {"name": "mqap"},
            "operator": {"name": "cx"},
            "moea": {"name": "nsga2", "parameters": {"population_size": 6}},
            "budget": {"unit": "generations", "value": 2},
            "seed": 9,
        }
    )
    result = run_configured_experiment(config, problem)
    assert result.requested_generations == 2
    assert result.seed == 9


def test_configured_budget_overrides_algorithm_generation_parameter():
    problem = MQAP(
        np.array([[0, 1], [1, 0]]),
        np.array([[[0, 1], [1, 0]], [[0, 2], [2, 0]]]),
    )
    config = ExperimentConfig.from_mapping(
        {
            "problem": {"name": "mqap"},
            "operator": {"name": "cx"},
            "moea": {
                "name": "nsga2",
                "parameters": {"population_size": 6, "generations": 9},
            },
            "budget": {"unit": "generations", "value": 2},
        }
    )
    result = run_configured_experiment(config, problem)
    assert result.requested_generations == 2


def test_configured_experiment_can_build_problem_from_registry():
    config = ExperimentConfig(
        ComponentConfig(
            "mqap",
            {
                "distance": np.array([[0, 1], [1, 0]]),
                "flows": np.array([[[0, 1], [1, 0]], [[0, 2], [2, 0]]]),
            },
        ),
        ComponentConfig("cx"),
        ComponentConfig("nsga2", {"population_size": 6}),
        seed=5,
    )
    result = run_configured_experiment(config)
    assert result.status == "completed"


def test_configured_instance_verifies_manifest_before_execution(tmp_path):
    instance_file = tmp_path / "sample.kc"
    instance_file.write_text("synthetic", encoding="utf-8")
    manifest = build_manifest(
        tmp_path,
        [{"id": "train:sample", "path": instance_file.name, "split": "train"}],
    )
    config = ExperimentConfig(
        ComponentConfig("mqap"),
        ComponentConfig("cx"),
        ComponentConfig("nsga2", {"population_size": 6, "generations": 1}),
    )
    problem = MQAP(
        np.array([[0, 1], [1, 0]]),
        np.array([[[0, 1], [1, 0]], [[0, 2], [2, 0]]]),
    )
    result = run_configured_instance(
        config,
        dataset_root=tmp_path,
        manifest=manifest,
        instance_id="train:sample",
        loader=lambda _: problem,
    )
    assert result.status == "completed"
