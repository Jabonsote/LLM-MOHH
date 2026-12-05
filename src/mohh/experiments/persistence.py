"""Persistence of typed MOEA results as immutable scientific artifacts."""

import json
import uuid
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from mohh.evaluation.contracts import (
    EvaluationContext,
    EvaluationResult,
    validate_result,
)
from mohh.experiments.result_validation import (
    artifact_hash,
    read_result_payload,
    verify_result_payload,
)
from mohh.moea.checkpoints import MoeaCheckpoint
from mohh.moea.contracts import MoeaResult
from mohh.storage import write_new_text


def save_result(
    directory: Path,
    result: MoeaResult,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Publish one result artifact without replacing an existing artifact."""
    if not directory.is_dir():
        raise ValueError("result directory must already exist")
    payload = result_payload(result, metadata)
    payload["artifact_id"] = str(uuid.uuid4())
    payload["content_sha256"] = artifact_hash(payload)
    path = directory / f"{payload['artifact_id']}.result.json"
    write_new_text(path, json.dumps(payload, indent=2, allow_nan=False) + "\n")
    return path


def result_payload(
    result: MoeaResult, metadata: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Convert a typed result into a JSON-compatible, schema-stable payload."""
    return {
        "schema_version": "moea-result-3",
        "metadata": dict(metadata or {}),
        "status": result.status,
        "seed": result.seed,
        "evaluations": result.evaluations,
        "generations": result.generations,
        "requested_generations": result.requested_generations,
        "completed_generations": result.completed_generations,
        "population_size": result.population_size,
        "solutions": np.asarray(result.solutions).tolist(),
        "front": np.asarray(result.front).tolist(),
        "adapter_setup_ns": result.adapter_setup_ns,
        "pymoo_run_ns": result.pymoo_run_ns,
        "initial_population": _array_payload(result.initial_population),
        "initial_objectives": _array_payload(result.initial_objectives),
        "checkpoints": [_checkpoint_payload(item) for item in result.checkpoints],
    }


def verify_result(path: Path) -> bool:
    """Verify checksum and shape coherence of one persisted result."""
    try:
        return verify_result_payload(read_result_payload(path))
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return False


def _array_payload(values: NDArray[Any] | None) -> list[Any] | None:
    return None if values is None else np.asarray(values).tolist()


def _checkpoint_payload(checkpoint: MoeaCheckpoint) -> dict[str, Any]:
    return {
        "requested_evaluations": checkpoint.requested_evaluations,
        "actual_evaluations": checkpoint.actual_evaluations,
        "generation": checkpoint.generation,
        "completed_generations": checkpoint.completed_generations,
        "population_size": checkpoint.population_size,
        "front": _array_payload(checkpoint.front),
        "solutions": _array_payload(checkpoint.solutions),
    }


def load_result(path: Path) -> MoeaResult:
    """Verify and reconstruct one persisted result artifact."""
    if not verify_result(path):
        raise ValueError("result artifact is invalid")
    payload = read_result_payload(path)
    checkpoints = tuple(
        MoeaCheckpoint(
            requested_evaluations=item["requested_evaluations"],
            actual_evaluations=item["actual_evaluations"],
            generation=item["generation"],
            completed_generations=item["completed_generations"],
            population_size=item["population_size"],
            front=(
                None
                if item["front"] is None
                else np.asarray(item["front"], dtype=np.float64)
            ),
            solutions=(
                None if item["solutions"] is None else np.asarray(item["solutions"])
            ),
        )
        for item in payload.get("checkpoints", [])
    )
    return MoeaResult(
        front=np.asarray(payload["front"], dtype=np.float64),
        solutions=np.asarray(payload["solutions"]),
        evaluations=payload["evaluations"],
        generations=payload["generations"],
        requested_generations=payload["requested_generations"],
        completed_generations=payload["completed_generations"],
        population_size=payload["population_size"],
        seed=payload["seed"],
        status=payload["status"],
        adapter_setup_ns=payload.get("adapter_setup_ns"),
        pymoo_run_ns=payload.get("pymoo_run_ns"),
        initial_population=(
            None
            if payload.get("initial_population") is None
            else np.asarray(payload["initial_population"])
        ),
        initial_objectives=(
            None
            if payload.get("initial_objectives") is None
            else np.asarray(payload["initial_objectives"], dtype=np.float64)
        ),
        checkpoints=checkpoints,
    )


def load_evaluation(
    path: Path,
    *,
    candidate_id: str,
    instance_id: str,
    context: EvaluationContext,
) -> EvaluationResult:
    """Load one persisted front into the shared ranking evaluation contract."""
    if instance_id not in context.instance_ids:
        raise ValueError("instance_id must belong to the evaluation context")
    result = load_result(path)
    evaluation = EvaluationResult(
        candidate_id,
        context,
        {instance_id: result.front},
        result.evaluations,
        result.status,
    )
    validate_result(evaluation)
    return evaluation
