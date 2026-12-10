"""Classical synthetic experiment use case."""

import importlib.metadata
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from mohh.adapters.pymoo_problem import PymooProblem
from mohh.configuration import DemoConfig
from mohh.configuration.models import BudgetConfig, ComponentConfig, ExperimentConfig
from mohh.core.identity import config_id, experiment_id
from mohh.core.provenance import experiment_provenance
from mohh.data.datasets_registry import load_verified_instance
from mohh.demo.demo_data import synthetic_configuration, synthetic_mqap
from mohh.moea import build_moea
from mohh.moea.contracts import Moea, MoeaResult, validate_seed
from mohh.problems import default_problem_registry
from mohh.problems.contracts import Problem
from mohh.problems.mqap import MQAP


def run_classical(settings: DemoConfig) -> dict[str, Any]:
    distance, flows = synthetic_mqap()
    config = synthetic_configuration(distance, flows, settings)
    experiment_config = _demo_experiment_config(distance, flows, settings)
    result = run_configured_experiment(
        experiment_config, MQAP(np.array(distance), np.array(flows))
    )
    provenance = experiment_provenance(
        Path(__file__).resolve().parents[1], distance, flows
    )
    experiment = _experiment_id(config, provenance)
    return _demo_payload(config, provenance, experiment, result)


def _demo_experiment_config(
    distance: list[list[int]], flows: list[list[list[int]]], settings: DemoConfig
) -> ExperimentConfig:
    return ExperimentConfig(
        ComponentConfig(
            "mqap", {"distance": np.array(distance), "flows": np.array(flows)}
        ),
        ComponentConfig(settings.operator),
        ComponentConfig(
            "moead",
            {"partitions": settings.partitions, "neighbors": settings.neighbors},
        ),
        budget=BudgetConfig(value=settings.generations),
        seed=settings.seed,
    )


def _demo_payload(
    config: dict[str, Any],
    provenance: dict[str, Any],
    experiment: str | None,
    result: MoeaResult,
) -> dict[str, Any]:
    return {
        "schema_version": "prototype-1",
        "config_id": config_id(config),
        "experiment_id": experiment,
        "configuration": config,
        "provenance": provenance,
        "dependencies": {
            "numpy": np.__version__,
            "pymoo": importlib.metadata.version("pymoo"),
        },
        "evaluations": result.evaluations,
        "generations": result.generations,
        "solutions": result.solutions.tolist(),
        "front": result.front.tolist(),
    }


def run_problem(problem: Problem, algorithm: Moea, *, seed: int) -> MoeaResult:
    """Run injected components through the public experiment boundary."""
    validate_seed(seed)
    return algorithm.run(problem, seed)


def run_experiment(problem: Problem, algorithm: Moea, *, seed: int) -> MoeaResult:
    """Execute injected scientific components through the public use case."""
    return run_problem(problem, algorithm, seed=seed)


def run_configured_experiment(
    config: ExperimentConfig, problem: Problem | None = None
) -> MoeaResult:
    """Resolve configured components and execute one domain problem."""
    if config.budget.unit != "generations":
        raise ValueError("the local experiment currently requires generation budget")
    selected_problem = problem or default_problem_registry().build(
        config.problem.name, **dict(config.problem.parameters or {})
    )
    parameters = dict(config.moea.parameters or {})
    parameters["generations"] = config.budget.value
    moea_config = ComponentConfig(config.moea.name, parameters)
    algorithm = build_moea(config.operator, moea_config)
    return run_experiment(PymooProblem(selected_problem), algorithm, seed=config.seed)


def run_configured_instance(
    config: ExperimentConfig,
    *,
    dataset_root: Path,
    manifest: dict[str, Any],
    instance_id: str,
    loader: Callable[[Path], Problem],
) -> MoeaResult:
    """Run configured components after identity-checked instance loading."""
    problem = load_verified_instance(dataset_root, manifest, instance_id, loader)
    return run_configured_experiment(config, problem)


def _experiment_id(config: dict[str, Any], provenance: dict[str, Any]) -> str | None:
    if provenance["lock_sha256"] is None:
        return None
    return experiment_id(
        config,
        dataset_sha256=provenance["dataset_sha256"],
        code_sha256=provenance["code_sha256"],
        lock_sha256=provenance["lock_sha256"],
    )
