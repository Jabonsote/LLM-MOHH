"""JSON codec for MOEA checkpoint artifacts."""

from typing import Any

import numpy as np
from numpy.typing import NDArray

from mohh.core.arrays import array_from_mapping, array_to_mapping
from mohh.moea.checkpoints import MoeaCheckpoint


def array_payload(values: NDArray[Any] | None) -> dict[str, Any] | None:
    """Convert an optional numeric array using the shared array codec."""
    return None if values is None else array_to_mapping(values)


def checkpoint_payload(checkpoint: MoeaCheckpoint) -> dict[str, Any]:
    """Convert one checkpoint into a stable JSON payload."""
    return {
        "requested_evaluations": checkpoint.requested_evaluations,
        "actual_evaluations": checkpoint.actual_evaluations,
        "generation": checkpoint.generation,
        "completed_generations": checkpoint.completed_generations,
        "population_size": checkpoint.population_size,
        "front": array_payload(checkpoint.front),
        "solutions": array_payload(checkpoint.solutions),
    }


def restore_checkpoints(payload: dict[str, Any]) -> tuple[MoeaCheckpoint, ...]:
    """Reconstruct checkpoints from a verified result payload."""
    return tuple(
        MoeaCheckpoint(
            requested_evaluations=item["requested_evaluations"],
            actual_evaluations=item["actual_evaluations"],
            generation=item["generation"],
            completed_generations=item["completed_generations"],
            population_size=item["population_size"],
            front=(
                None
                if item["front"] is None
                else _restore_array(item["front"], dtype=np.float64)
            ),
            solutions=(
                None
                if item["solutions"] is None
                else _restore_array(item["solutions"])
            ),
        )
        for item in payload.get("checkpoints", [])
    )


def _restore_array(value: Any, dtype: Any | None = None) -> NDArray[Any]:
    """Read the shared codec while keeping old list checkpoints readable."""
    array = array_from_mapping(value) if isinstance(value, dict) else np.asarray(value)
    return np.asarray(array, dtype=dtype) if dtype is not None else array
