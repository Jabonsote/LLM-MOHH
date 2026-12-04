"""Typed data exchanged between candidate generation and scientific evaluation."""

from dataclasses import dataclass
from typing import Mapping

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class EvaluationContext:
    """Identity of the conditions under which candidates were evaluated."""

    context_id: str
    instance_ids: tuple[str, ...]
    moea_id: str
    seed: int
    budget_id: str


@dataclass(frozen=True)
class EvaluationResult:
    """Raw candidate result before ranking or fitness transformation."""

    candidate_id: str
    context: EvaluationContext
    fronts: Mapping[str, NDArray[np.float64]]
    evaluations: int
    status: str = "completed"


def validate_result(result: EvaluationResult) -> None:
    """Reject incomplete or dimensionally inconsistent scientific results."""
    if not result.candidate_id or not result.context.context_id:
        raise ValueError("candidate and context identities are required")
    if not result.fronts or set(result.fronts) != set(result.context.instance_ids):
        raise ValueError("results must contain exactly the declared instances")
    if result.evaluations < 0:
        raise ValueError("evaluations cannot be negative")
    dimensions = set()
    for front in result.fronts.values():
        array = np.asarray(front, dtype=np.float64)
        if array.ndim != 2 or array.shape[0] == 0 or not np.isfinite(array).all():
            raise ValueError("fronts must be nonempty finite matrices")
        dimensions.add(array.shape[1])
    if len(dimensions) != 1:
        raise ValueError("all instance fronts must have the same objective count")
