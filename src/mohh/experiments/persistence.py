"""Persistence of typed MOEA results as immutable scientific artifacts."""

import json
import uuid
from pathlib import Path
from typing import Any

import numpy as np

from mohh.core.storage import json_bytes, write_new_bytes
from mohh.evaluation.contracts import (
    EvaluationContext,
    EvaluationResult,
    validate_result,
)
from mohh.experiments._result_checkpoint_codec import (
    _restore_array,
    array_payload,
    checkpoint_payload,
    restore_checkpoints,
)
from mohh.experiments.result_validation import (
    artifact_hash,
    read_result_payload,
    verify_result_payload,
)
from mohh.moea.contracts import MoeaResult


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
    write_new_bytes(
        path, json_bytes(payload, indent=2, ensure_ascii=True, sort_keys=False)
    )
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
        "initial_population": array_payload(result.initial_population),
        "initial_objectives": array_payload(result.initial_objectives),
        "checkpoints": [checkpoint_payload(item) for item in result.checkpoints],
    }


def verify_result(path: Path) -> bool:
    """Verify checksum and shape coherence of one persisted result."""
    try:
        return verify_result_payload(read_result_payload(path))
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return False


def load_result(path: Path) -> MoeaResult:
    """Verify and reconstruct one persisted result artifact."""
    if not verify_result(path):
        raise ValueError("result artifact is invalid")
    payload = read_result_payload(path)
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
            else _restore_array(payload["initial_population"])
        ),
        initial_objectives=(
            None
            if payload.get("initial_objectives") is None
            else _restore_array(payload["initial_objectives"], dtype=np.float64)
        ),
        checkpoints=restore_checkpoints(payload),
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
