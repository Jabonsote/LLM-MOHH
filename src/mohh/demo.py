"""A small, independently defined mQAP/MOEA-D demonstration.

This is not the Morales search protocol or a scientific regression fixture.
"""

import hashlib
import importlib.metadata
import json
import platform
import sys
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import rfc8785
from pymoo.core.mutation import Mutation  # type: ignore[import-untyped]

from mohh.adapters.pymoo_problem import PymooProblem
from mohh.classical import PermutationCrossover
from mohh.configuration import DemoConfig
from mohh.identity import config_id, experiment_id
from mohh.moea import MoeadAdapter, MoeadConfig
from mohh.problems.mqap import MQAP
from mohh.storage import write_new_text


class NoMutation(Mutation):  # type: ignore[misc]
    def _do(self, problem, X, **kwargs):  # type: ignore[no-untyped-def]
        return X


def _provenance(distance: list[Any], flows: list[Any]) -> dict[str, Any]:
    """Hash the effective package tree and lockfile when available."""
    dataset_hash = hashlib.sha256(rfc8785.dumps({"distance": distance, "flows": flows}))
    source_dir = Path(__file__).resolve().parent
    files = {
        path.relative_to(source_dir).as_posix(): hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
        for path in sorted(source_dir.rglob("*.py"))
    }
    source_hash = hashlib.sha256(rfc8785.dumps(files)).hexdigest()
    lock_path = next(
        (
            parent / "uv.lock"
            for parent in (source_dir, *source_dir.parents)
            if (parent / "uv.lock").is_file()
        ),
        None,
    )
    lock_hash = (
        hashlib.sha256(lock_path.read_bytes()).hexdigest() if lock_path else None
    )
    return {
        "dataset_sha256": dataset_hash.hexdigest(),
        "code_sha256": source_hash,
        "lock_sha256": lock_hash,
        "python": sys.version,
        "platform": sys.platform,
        "machine": platform.machine(),
    }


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
    provenance = _provenance(distance, flows)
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


def save_run(directory: Path, observation: dict[str, Any]) -> Path:
    """Create a unique result manifest without overwriting an earlier run."""
    if not directory.is_dir():
        raise ValueError("output directory must already exist")
    if observation.get("experiment_id") is None:
        raise ValueError("repository lockfile is required to save a verifiable run")
    run_id = str(uuid.uuid4())
    path = directory / f"{run_id}.json"
    payload = {"run_id": run_id, **observation}
    payload["content_sha256"] = manifest_hash(payload)
    serialized = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    write_new_text(path, serialized)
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
        valid = bool(
            isinstance(payload, dict)
            and payload.get("content_sha256") == manifest_hash(payload)
            and payload.get("config_id") == config_id(payload["configuration"])
        )
        if not valid or payload.get("experiment_id") is None:
            return False
        provenance = payload["provenance"]
        config = payload["configuration"]
        dataset_hash = hashlib.sha256(
            rfc8785.dumps({"distance": config["distance"], "flows": config["flows"]})
        ).hexdigest()
        if dataset_hash != provenance["dataset_sha256"]:
            return False
        return bool(
            payload["experiment_id"]
            == experiment_id(
                config,
                dataset_sha256=provenance["dataset_sha256"],
                code_sha256=provenance["code_sha256"],
                lock_sha256=provenance["lock_sha256"],
            )
        )
    except (OSError, ValueError, KeyError, TypeError):
        return False
