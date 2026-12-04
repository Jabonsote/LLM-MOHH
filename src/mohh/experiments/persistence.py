"""Persistence of typed MOEA results as immutable scientific artifacts."""

import hashlib
import json
import uuid
from pathlib import Path
from typing import Any

import numpy as np

from mohh.evaluation.contracts import (
    EvaluationContext,
    EvaluationResult,
    validate_result,
)
from mohh.moea.contracts import MoeaResult
from mohh.storage import write_new_text

_RESULT_FIELDS = {
    "schema_version",
    "metadata",
    "status",
    "seed",
    "evaluations",
    "generations",
    "requested_generations",
    "completed_generations",
    "population_size",
    "solutions",
    "front",
    "artifact_id",
    "content_sha256",
}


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
        "schema_version": "moea-result-1",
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
    }


def verify_result(path: Path) -> bool:
    """Verify checksum and shape coherence of one persisted result."""
    try:
        payload = _read_payload(path)
        return bool(
            isinstance(payload, dict)
            and set(payload) == _RESULT_FIELDS
            and _valid_result_header(payload)
            and payload["content_sha256"] == artifact_hash(payload)
            and _valid_result_bounds(payload)
            and _valid_result_arrays(payload)
        )
    except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
        return False


def _valid_result_header(payload: dict[str, Any]) -> bool:
    integer_fields = (
        "seed",
        "evaluations",
        "generations",
        "requested_generations",
        "completed_generations",
        "population_size",
    )
    return (
        isinstance(payload["artifact_id"], str)
        and bool(payload["artifact_id"])
        and isinstance(payload["metadata"], dict)
        and isinstance(payload["status"], str)
        and bool(payload["status"].strip())
        and all(type(payload[field]) is int for field in integer_fields)
        and payload["schema_version"] == "moea-result-1"
    )


def _valid_result_bounds(payload: dict[str, Any]) -> bool:
    return bool(
        payload["seed"] >= 0
        and payload["evaluations"] >= 0
        and payload["generations"] >= 0
        and payload["requested_generations"] >= 1
        and payload["population_size"] >= 1
        and 0 <= payload["completed_generations"] <= payload["requested_generations"]
        and payload["generations"] >= payload["completed_generations"]
    )


def _valid_result_arrays(payload: dict[str, Any]) -> bool:
    front = np.asarray(payload["front"], dtype=np.float64)
    solutions = np.asarray(payload["solutions"])
    numeric_solutions = np.issubdtype(solutions.dtype, np.number)
    finite_solutions = (
        bool(np.isfinite(solutions).all()) if numeric_solutions else False
    )
    return (
        front.ndim == 2
        and front.shape[0] > 0
        and front.shape[1] > 0
        and solutions.ndim > 0
        and len(solutions) == len(front)
        and bool(np.isfinite(front).all())
        and numeric_solutions
        and finite_solutions
    )


def load_result(path: Path) -> MoeaResult:
    """Verify and reconstruct one persisted result artifact."""
    if not verify_result(path):
        raise ValueError("result artifact is invalid")
    payload = _read_payload(path)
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


def artifact_hash(payload: dict[str, Any]) -> str:
    """Hash an artifact without including its own checksum."""
    unsigned = {key: value for key, value in payload.items() if key != "content_sha256"}
    encoded = json.dumps(
        unsigned,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _read_payload(path: Path) -> dict[str, Any]:
    payload = json.loads(
        path.read_text(encoding="utf-8"), object_pairs_hook=_reject_duplicate_keys
    )
    if not isinstance(payload, dict):
        raise ValueError("result artifact must contain a JSON object")
    return payload


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result
