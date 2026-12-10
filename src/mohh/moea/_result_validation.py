"""Validation and freezing helpers for MOEA scientific results."""

from typing import Any

import numpy as np
from numpy.typing import NDArray

from mohh.core.arrays import immutable_copy
from mohh.moea.checkpoints import MoeaCheckpoint


def validate_solutions(solutions: NDArray[Any]) -> None:
    """Require a numeric, finite decision matrix."""
    if not np.issubdtype(solutions.dtype, np.number):
        raise ValueError("solutions must contain numeric decision values")
    if not np.isfinite(solutions).all():
        raise ValueError("solutions must contain finite decision values")


def validate_checkpoints(
    checkpoints: tuple[MoeaCheckpoint, ...],
    objective_count: int,
    decision_width: int,
    final_evaluations: int,
) -> None:
    """Require ordered unique budgets and compatible captured arrays."""
    budgets = tuple(item.requested_evaluations for item in checkpoints)
    if tuple(sorted(set(budgets))) != budgets:
        raise ValueError("MOEA checkpoints must be ordered by unique budgets")
    previous_evaluations = 0
    for item in checkpoints:
        if not item.captured:
            continue
        if (
            item.front is None
            or item.solutions is None
            or item.actual_evaluations is None
        ):
            raise ValueError("captured checkpoints require result data")
        if item.actual_evaluations < previous_evaluations:
            raise ValueError("checkpoint evaluations must be non-decreasing")
        previous_evaluations = item.actual_evaluations
        if (
            item.front.shape[1] != objective_count
            or item.solutions.shape[1] != decision_width
            or item.actual_evaluations > final_evaluations
        ):
            raise ValueError("checkpoint arrays or counters are incompatible")


def validate_timings(*values: int | None) -> None:
    """Require non-negative integer phase timings when present."""
    if any(
        value is not None and (type(value) is not int or value < 0) for value in values
    ):
        raise ValueError("MOEA phase timings must be non-negative integers")


def copy_initial_cohort(
    solutions: NDArray[Any] | None,
    values: NDArray[np.float64] | None,
    objective_count: int,
    solution_width: int | None,
) -> tuple[NDArray[Any] | None, NDArray[np.float64] | None]:
    """Validate and freeze optional paired initial decisions and objectives."""
    if solutions is None and values is None:
        return None, None
    if solutions is None or values is None:
        raise ValueError("initial solutions and objectives must be provided together")
    initial = np.array(solutions, copy=True)
    objectives = np.array(values, dtype=np.float64, copy=True)
    if (
        initial.ndim != 2
        or not len(initial)
        or solution_width is None
        or initial.shape[1] != solution_width
        or objectives.ndim != 2
        or objectives.shape != (len(initial), objective_count)
        or not np.isfinite(objectives).all()
    ):
        raise ValueError(
            "initial objectives must match initial solutions and objectives"
        )
    validate_solutions(initial)
    return immutable_copy(initial), immutable_copy(objectives)
