"""JSON codec for MOEA checkpoint artifacts."""

from typing import Any

import numpy as np
from numpy.typing import NDArray

from mohh.moea.checkpoints import MoeaCheckpoint


def array_payload(values: NDArray[Any] | None) -> list[Any] | None:
    """Convert an optional numeric array into a JSON list."""
    return None if values is None else np.asarray(values).tolist()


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
                else np.asarray(item["front"], dtype=np.float64)
            ),
            solutions=(
                None if item["solutions"] is None else np.asarray(item["solutions"])
            ),
        )
        for item in payload.get("checkpoints", [])
    )
