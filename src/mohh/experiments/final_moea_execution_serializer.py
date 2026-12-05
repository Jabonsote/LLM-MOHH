"""Serialize one MOEA execution and its requested checkpoint evidence."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from mohh.moea.checkpoints import MoeaCheckpoint


def serialize_moea_execution(
    *,
    run_id: str,
    identity: Mapping[str, Any],
    elapsed_ns: int,
    checkpoints: Sequence[MoeaCheckpoint],
) -> dict[str, Any]:
    """Build a JSON-safe payload while retaining each array's dtype and shape.

    Every requested budget is emitted. Uncaptured checkpoints retain their
    status and null counters; captured checkpoints include counters, front,
    and decision solutions.
    """
    _require_non_empty_string(run_id, "run_id")
    if type(elapsed_ns) is not int or elapsed_ns < 0:
        raise ValueError("elapsed_ns must be a non-negative integer")
    _validate_identity(identity)
    _validate_checkpoints(checkpoints)

    return {
        "schema": "moea-execution-evidence-1",
        "run_id": run_id,
        "identity": dict(identity),
        "timing": {"elapsed_ns": elapsed_ns},
        "checkpoints": [_checkpoint_payload(item) for item in checkpoints],
    }


def _checkpoint_payload(checkpoint: MoeaCheckpoint) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "requested_evaluations": checkpoint.requested_evaluations,
        "status": "captured" if checkpoint.captured else "not_captured",
        "actual_evaluations": checkpoint.actual_evaluations,
        "generation": checkpoint.generation,
        "completed_generations": checkpoint.completed_generations,
        "population_size": checkpoint.population_size,
    }
    if checkpoint.captured:
        if checkpoint.front is None or checkpoint.solutions is None:
            raise ValueError("captured checkpoint is missing front or solutions")
        payload["front"] = _array_payload(checkpoint.front)
        payload["solutions"] = _array_payload(checkpoint.solutions)
    else:
        payload["front"] = None
        payload["solutions"] = None
    return payload


def _array_payload(values: NDArray[Any]) -> dict[str, Any]:
    array = np.asarray(values)
    if array.dtype.kind not in "biufUS":
        raise ValueError(f"unsupported scientific array dtype: {array.dtype}")
    if array.dtype.kind == "f" and not np.isfinite(array).all():
        raise ValueError("scientific arrays cannot contain non-finite values")
    return {
        "dtype": array.dtype.str,
        "shape": list(array.shape),
        "values": array.tolist(),
    }


def _validate_identity(identity: Mapping[str, Any]) -> None:
    if not isinstance(identity, Mapping):
        raise ValueError("identity must be a mapping")
    for key, value in identity.items():
        _require_non_empty_string(key, "identity key")
        if not isinstance(value, (str, int, float, bool, type(None))):
            raise ValueError("identity values must be JSON scalar values")
        if isinstance(value, float) and not np.isfinite(value):
            raise ValueError("identity values cannot contain non-finite numbers")


def _validate_checkpoints(checkpoints: Sequence[MoeaCheckpoint]) -> None:
    if not isinstance(checkpoints, Sequence) or isinstance(checkpoints, (str, bytes)):
        raise ValueError("checkpoints must be a sequence")
    budgets = [item.requested_evaluations for item in checkpoints]
    if len(budgets) != len(set(budgets)):
        raise ValueError("requested checkpoint budgets must be unique")
    if budgets != sorted(budgets):
        raise ValueError("requested checkpoint budgets must be sorted")


def _require_non_empty_string(value: Any, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")


__all__ = ["serialize_moea_execution"]
