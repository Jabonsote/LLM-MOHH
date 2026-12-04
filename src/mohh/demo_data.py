"""Small synthetic data fixture used by the classical demonstration."""

from typing import Any


def synthetic_mqap() -> tuple[list[list[int]], list[list[list[int]]]]:
    """Return the stable three-facility, two-objective fixture."""
    return (
        [[0, 2, 4], [2, 0, 3], [4, 3, 0]],
        [
            [[0, 1, 3], [1, 0, 2], [3, 2, 0]],
            [[0, 3, 1], [3, 0, 2], [1, 2, 0]],
        ],
    )


def synthetic_configuration(
    distance: list[list[int]], flows: list[list[list[int]]], settings: Any
) -> dict[str, Any]:
    return {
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
