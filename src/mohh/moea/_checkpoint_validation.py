"""Validation helpers for MOEA checkpoint records and budget schedules."""

from typing import Any

import numpy as np
from numpy.typing import NDArray

from mohh.core.arrays import immutable_copy


def validate_requested(requested_evaluations: int) -> None:
    if type(requested_evaluations) is not int or requested_evaluations < 1:
        raise ValueError("checkpoint budget must be a positive integer")


def validate_uncaptured(values: tuple[Any, ...]) -> None:
    """Reject result data attached to an uncaptured budget boundary."""
    if any(value is not None for value in values):
        raise ValueError("uncaptured checkpoints cannot contain result data")


def validate_counters(
    actual_evaluations: int | None,
    generation: int | None,
    completed_generations: int | None,
    population_size: int | None,
) -> None:
    """Require coherent counters for a captured generation boundary."""
    counters = (actual_evaluations, generation, completed_generations, population_size)
    if any(type(value) is not int or value < 0 for value in counters):
        raise ValueError("captured checkpoint counters must be non-negative integers")
    if population_size == 0 or generation == 0:
        raise ValueError("captured checkpoints require a generation and population")
    if actual_evaluations == 0:
        raise ValueError("captured checkpoints require an evaluation")
    if generation is None or completed_generations is None:
        raise ValueError("captured checkpoints require generation counters")
    if completed_generations != generation - 1:
        raise ValueError("checkpoint generation counters are inconsistent")


def normalized_arrays(
    front: NDArray[np.float64] | None, solutions: NDArray[Any] | None
) -> tuple[NDArray[np.float64], NDArray[Any]]:
    """Copy checkpoint arrays and require compatible shapes."""
    copied_front = immutable_copy(front, dtype=np.float64)
    copied_solutions = immutable_copy(solutions)
    if (
        copied_front.ndim != 2
        or not copied_front.shape[0]
        or not np.isfinite(copied_front).all()
        or copied_solutions.ndim != 2
        or len(copied_front) != len(copied_solutions)
    ):
        raise ValueError("checkpoint front and solutions must be compatible")
    return copied_front, copied_solutions


def validate_budgets(budgets: tuple[int, ...]) -> None:
    """Accept only sorted, unique, positive evaluation budgets."""
    if not budgets or any(type(value) is not int or value < 1 for value in budgets):
        raise ValueError("evaluation budgets must be positive integers")
    if tuple(sorted(set(budgets))) != budgets:
        raise ValueError("evaluation budgets must be sorted and unique")
