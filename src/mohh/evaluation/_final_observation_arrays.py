"""Read-only numeric array preparation for final observations."""

from typing import Any

import numpy as np
from numpy.typing import NDArray

from mohh.core.arrays import immutable_copy


def readonly_matrix(values: Any, name: str) -> NDArray[np.float64] | None:
    """Return a frozen finite float matrix or None."""
    if values is None:
        return None
    matrix = np.array(values, dtype=np.float64, copy=True)
    if matrix.ndim != 2 or not matrix.shape[0] or not np.isfinite(matrix).all():
        raise ValueError(f"{name} must be a nonempty finite matrix")
    return immutable_copy(matrix)


def readonly_decisions(values: Any) -> NDArray[Any] | None:
    """Return a frozen finite numeric decision matrix or None."""
    if values is None:
        return None
    matrix = np.array(values, copy=True)
    if (
        matrix.ndim != 2
        or not matrix.shape[0]
        or not np.issubdtype(matrix.dtype, np.number)
        or not np.isfinite(matrix).all()
    ):
        raise ValueError("initial_population must be a nonempty finite numeric matrix")
    return immutable_copy(matrix)


def validate_initial_cohort(
    initial: NDArray[Any] | None,
    objectives: NDArray[np.float64] | None,
    objective_count: int,
    population_size: int,
) -> None:
    """Require paired initial matrices with compatible objective width.

    ``population_size`` describes the final MOEA population; it is not a
    constraint on the independently captured initial cohort.
    """
    if (initial is None) != (objectives is None):
        raise ValueError("initial solutions and objectives must be provided together")
    if initial is not None and (
        objectives is None
        or len(initial) != len(objectives)
        or objectives.shape[1] != objective_count
    ):
        raise ValueError("initial solutions and objectives have incompatible shapes")


def validate_elapsed_time(*values: int | None) -> None:
    """Reject negative or non-integer MOEA timings."""
    if any(
        value is not None and (type(value) is not int or value < 0) for value in values
    ):
        raise ValueError("MOEA timings must be non-negative integers")
