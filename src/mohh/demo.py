"""A small, independently defined mQAP/MOEA-D demonstration.

This is not the Morales search protocol or a scientific regression fixture.
"""

import hashlib
import importlib.metadata
import json
import uuid
from pathlib import Path
from typing import Any

import numpy as np
from pymoo.algorithms.moo.moead import MOEAD  # type: ignore[import-untyped]
from pymoo.core.mutation import Mutation  # type: ignore[import-untyped]
from pymoo.operators.sampling.rnd import PermutationRandomSampling  # type: ignore[import-untyped]
from pymoo.optimize import minimize  # type: ignore[import-untyped]
from pymoo.util.ref_dirs import get_reference_directions  # type: ignore[import-untyped]

from mohh.classical import PermutationCrossover
from mohh.configuration import DemoConfig
from mohh.identity import config_id
from mohh.mqap import MQAP


class NoMutation(Mutation):  # type: ignore[misc]
    def _do(self, problem, X, **kwargs):  # type: ignore[no-untyped-def]
        return X


def run_demo(method: str, seed: int) -> dict[str, Any]:
    """Execute the default short, sequential run."""
    return run_experiment(DemoConfig(operator=method, seed=seed))


def run_experiment(settings: DemoConfig) -> dict[str, Any]:
    """Execute a synthetic run; budgets are generations, not evaluations."""
    distance = [[0, 2, 4], [2, 0, 3], [4, 3, 0]]
    flows = [
        [[0, 1, 3], [1, 0, 2], [3, 2, 0]],
        [[0, 3, 1], [3, 0, 2], [1, 2, 0]],
    ]
    config = {
        "problem": "synthetic-mqap-3",
        "distance": distance,
        "flows": flows,
        "operator": settings.operator,
        "seed": settings.seed,
        "algorithm": "pymoo-moead",
        "reference_partitions": settings.partitions,
        "neighbors": settings.neighbors,
        "generations": settings.generations,
    }
    problem = MQAP(np.array(distance), np.array(flows))
    directions = get_reference_directions(
        "das-dennis", 2, n_partitions=settings.partitions
    )
    algorithm = MOEAD(
        ref_dirs=directions,
        n_neighbors=settings.neighbors,
        sampling=PermutationRandomSampling(),
        crossover=PermutationCrossover(settings.operator),
        mutation=NoMutation(),
    )
    result = minimize(
        problem,
        algorithm,
        ("n_gen", settings.generations),
        seed=settings.seed,
        verbose=False,
    )
    return {
        "schema_version": "prototype-1",
        "config_id": config_id(config),
        "configuration": config,
        "dependencies": {
            "numpy": np.__version__,
            "pymoo": importlib.metadata.version("pymoo"),
        },
        "evaluations": int(result.algorithm.evaluator.n_eval),
        "solutions": np.asarray(result.X).tolist(),
        "front": np.asarray(result.F).tolist(),
    }


def save_run(directory: Path, observation: dict[str, Any]) -> Path:
    """Create a unique result manifest without overwriting an earlier run."""
    if not directory.is_dir():
        raise ValueError("output directory must already exist")
    run_id = str(uuid.uuid4())
    path = directory / f"{run_id}.json"
    payload = {"run_id": run_id, **observation}
    payload["content_sha256"] = manifest_hash(payload)
    serialized = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    with path.open("x", encoding="utf-8") as stream:
        stream.write(serialized)
    return path


def manifest_hash(payload: dict[str, Any]) -> str:
    """Hash the manifest content, excluding the checksum itself."""
    content = {key: value for key, value in payload.items() if key != "content_sha256"}
    encoded = json.dumps(
        content,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def verify_run(path: Path) -> bool:
    """Check content and scientific-configuration integrity."""
    try:
        with path.open(encoding="utf-8") as stream:
            payload = json.load(stream)
        return bool(
            isinstance(payload, dict)
            and payload.get("content_sha256") == manifest_hash(payload)
            and payload.get("config_id") == config_id(payload["configuration"])
        )
    except (OSError, ValueError, KeyError, TypeError):
        return False
