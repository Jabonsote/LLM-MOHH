"""A small, independently defined mQAP/MOEA-D demonstration.

This is not the Morales search protocol or a scientific regression fixture.
"""

import importlib.metadata
from pathlib import Path
from typing import Any

import numpy as np
from pymoo.core.mutation import Mutation  # type: ignore[import-untyped]

from mohh.adapters.pymoo_crossover import PermutationCrossover
from mohh.adapters.pymoo_problem import PymooProblem
from mohh.configuration import DemoConfig
from mohh.demo_data import synthetic_configuration, synthetic_mqap
from mohh.identity import config_id, experiment_id
from mohh.manifest import manifest_hash, save_run, verify_run
from mohh.moea import MoeadAdapter, MoeadConfig
from mohh.problems.mqap import MQAP

__all__ = ["manifest_hash", "run_demo", "run_experiment", "save_run", "verify_run"]
from mohh.provenance import experiment_provenance


class NoMutation(Mutation):  # type: ignore[misc]
    def _do(self, problem, X, **kwargs):  # type: ignore[no-untyped-def]
        return X


def run_demo(method: str, seed: int) -> dict[str, Any]:
    """Execute the default short, sequential run."""
    return run_experiment(DemoConfig(operator=method, seed=seed))


def run_experiment(settings: DemoConfig) -> dict[str, Any]:
    """Execute a synthetic run; budgets are generations, not evaluations."""
    distance, flows = synthetic_mqap()
    config = synthetic_configuration(distance, flows, settings)
    problem = PymooProblem(MQAP(np.array(distance), np.array(flows)))
    result = MoeadAdapter(PermutationCrossover(settings.operator), NoMutation()).run(
        problem,
        MoeadConfig(
            partitions=settings.partitions,
            neighbors=settings.neighbors,
            generations=settings.generations,
        ),
        seed=settings.seed,
    )
    provenance = experiment_provenance(Path(__file__).resolve().parent, distance, flows)
    experimental_id = None
    if provenance["lock_sha256"] is not None:
        experimental_id = experiment_id(
            config,
            dataset_sha256=provenance["dataset_sha256"],
            code_sha256=provenance["code_sha256"],
            lock_sha256=provenance["lock_sha256"],
        )
    return {
        "schema_version": "prototype-1",
        "config_id": config_id(config),
        "experiment_id": experimental_id,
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
