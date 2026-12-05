"""Schema and integrity validation for persisted MOEA result artifacts."""

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from mohh.experiments.checkpoint_validation import valid_checkpoints

_FIELDS_V1 = {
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
_FIELDS_V2 = _FIELDS_V1 | {
    "adapter_setup_ns",
    "pymoo_run_ns",
    "initial_population",
    "initial_objectives",
}
_FIELDS_V3 = _FIELDS_V2 | {"checkpoints"}


def verify_result_payload(payload: object) -> bool:
    """Validate supported schema, content hash, arrays, and budget fields."""
    try:
        return bool(
            isinstance(payload, dict)
            and _has_supported_schema(payload)
            and _valid_header(payload)
            and payload["content_sha256"] == artifact_hash(payload)
            and _valid_bounds(payload)
            and _valid_arrays(payload)
            and _valid_timings(payload)
            and _valid_initial_cohort(payload)
            and valid_checkpoints(payload)
        )
    except (ValueError, TypeError, KeyError):
        return False


def read_result_payload(path: Path) -> dict[str, Any]:
    """Read a result JSON object while rejecting duplicate keys."""
    payload = json.loads(
        path.read_text(encoding="utf-8"), object_pairs_hook=_reject_duplicate_keys
    )
    if not isinstance(payload, dict):
        raise ValueError("result artifact must contain a JSON object")
    return payload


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


def _has_supported_schema(payload: dict[str, Any]) -> bool:
    version = payload.get("schema_version")
    if version == "moea-result-1":
        fields = _FIELDS_V1
    elif version == "moea-result-2":
        fields = _FIELDS_V2
    elif version == "moea-result-3":
        fields = _FIELDS_V3
    else:
        return False
    return fields is not None and set(payload) == fields


def _valid_header(payload: dict[str, Any]) -> bool:
    integers = (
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
        and all(type(payload[name]) is int for name in integers)
    )


def _valid_bounds(payload: dict[str, Any]) -> bool:
    return bool(
        payload["seed"] >= 0
        and payload["evaluations"] >= 0
        and payload["generations"] >= 0
        and payload["requested_generations"] >= 1
        and payload["population_size"] >= 1
        and 0 <= payload["completed_generations"] <= payload["requested_generations"]
        and payload["generations"] >= payload["completed_generations"]
    )


def _valid_arrays(payload: dict[str, Any]) -> bool:
    front = np.asarray(payload["front"], dtype=np.float64)
    solutions = np.asarray(payload["solutions"])
    return bool(
        front.ndim == 2
        and front.shape[0] > 0
        and front.shape[1] > 0
        and solutions.ndim == 2
        and len(solutions) == len(front)
        and np.isfinite(front).all()
        and np.issubdtype(solutions.dtype, np.number)
        and np.isfinite(solutions).all()
    )


def _valid_timings(payload: dict[str, Any]) -> bool:
    if payload["schema_version"] == "moea-result-1":
        return True
    return all(
        value is None or (type(value) is int and value >= 0)
        for value in (payload["adapter_setup_ns"], payload["pymoo_run_ns"])
    )


def _valid_initial_cohort(payload: dict[str, Any]) -> bool:
    if payload["schema_version"] == "moea-result-1":
        return True
    decisions, objectives = payload["initial_population"], payload["initial_objectives"]
    if decisions is None or objectives is None:
        return decisions is None and objectives is None
    decision_array = np.asarray(decisions)
    objective_array = np.asarray(objectives, dtype=np.float64)
    return bool(
        decision_array.ndim == 2
        and decision_array.shape[0] > 0
        and decision_array.shape[1] == np.asarray(payload["solutions"]).shape[1]
        and objective_array.ndim == 2
        and decision_array.shape[0] == objective_array.shape[0]
        and objective_array.shape[1] == np.asarray(payload["front"]).shape[1]
        and np.issubdtype(decision_array.dtype, np.number)
        and np.isfinite(decision_array).all()
        and np.isfinite(objective_array).all()
    )


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result
