"""Validation for persisted MOEA evaluation-budget snapshots."""

from typing import Any

import numpy as np
from numpy.typing import NDArray

from mohh.core.arrays import array_from_mapping


def _array(value: object, dtype: Any | None = None) -> NDArray[Any]:
    result = array_from_mapping(value) if isinstance(value, dict) else np.asarray(value)
    return np.asarray(result, dtype=dtype) if dtype is not None else result


def valid_checkpoints(payload: dict[str, Any]) -> bool:
    checkpoints = payload.get("checkpoints", [])
    if not isinstance(checkpoints, list):
        return False
    previous_budget = previous_evaluations = 0
    final_front = np.asarray(payload["front"], dtype=np.float64)
    final_solutions = np.asarray(payload["solutions"])
    for checkpoint in checkpoints:
        if not isinstance(checkpoint, dict) or set(checkpoint) != _CHECKPOINT_FIELDS:
            return False
        budget = checkpoint["requested_evaluations"]
        actual = checkpoint["actual_evaluations"]
        if type(budget) is not int or budget <= previous_budget:
            return False
        previous_budget = budget
        if actual is None:
            if any(checkpoint[name] is not None for name in _RESULT_FIELDS):
                return False
            continue
        if not _valid_captured_checkpoint(
            checkpoint,
            actual,
            previous_evaluations,
            payload["evaluations"],
            payload["generations"],
            final_front.shape[1],
            final_solutions.shape[1],
        ):
            return False
        previous_evaluations = actual
    return True


_CHECKPOINT_FIELDS = {
    "requested_evaluations",
    "actual_evaluations",
    "generation",
    "completed_generations",
    "population_size",
    "front",
    "solutions",
}
_RESULT_FIELDS = {
    "generation",
    "completed_generations",
    "population_size",
    "front",
    "solutions",
}


def _valid_captured_checkpoint(
    checkpoint: dict[str, Any],
    actual: object,
    previous_evaluations: int,
    final_evaluations: int,
    final_generation: int,
    objective_count: int,
    decision_width: int,
) -> bool:
    generation = checkpoint["generation"]
    completed = checkpoint["completed_generations"]
    population_size = checkpoint["population_size"]
    if (
        type(actual) is not int
        or actual < 1
        or actual < previous_evaluations
        or actual > final_evaluations
        or type(generation) is not int
        or not 1 <= generation <= final_generation
        or type(completed) is not int
        or completed != generation - 1
        or type(population_size) is not int
        or population_size < 1
    ):
        return False
    front = _array(checkpoint["front"], dtype=np.float64)
    solutions = _array(checkpoint["solutions"])
    return bool(
        front.ndim == 2
        and len(front) > 0
        and front.shape[1] == objective_count
        and np.isfinite(front).all()
        and solutions.ndim == 2
        and len(solutions) == len(front)
        and solutions.shape[1] == decision_width
        and np.issubdtype(solutions.dtype, np.number)
        and np.isfinite(solutions).all()
    )
