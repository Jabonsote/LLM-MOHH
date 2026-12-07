"""Typed result contract exchanged between candidate generation and evaluation.

The subject/context identities live in :mod:`mohh.evaluation.context` and the
per-instance evidence in :mod:`mohh.evaluation.evidence`; both are re-exported
here so existing importers keep a single stable entry point.
"""

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

import numpy as np
from numpy.typing import NDArray

from mohh.evaluation.context import EvaluationContext, EvaluationSubject
from mohh.evaluation.evidence import CandidateInstanceResult, InitialPopulationSnapshot

__all__ = [
    "CandidateInstanceResult",
    "EvaluationContext",
    "EvaluationResult",
    "EvaluationSubject",
    "InitialPopulationSnapshot",
    "validate_result",
]


@dataclass(frozen=True)
class EvaluationResult:
    """Raw candidate result before ranking or fitness transformation."""

    candidate_id: str
    context: EvaluationContext
    fronts: Mapping[str, NDArray[np.float64]]
    evaluations: int
    status: str = "completed"
    instance_results: Mapping[str, CandidateInstanceResult] | None = None
    initial_populations: Mapping[str, InitialPopulationSnapshot] | None = None

    @property
    def instance_seeds(self) -> Mapping[str, int]:
        """Effective per-instance seeds derived from the immutable context."""
        return MappingProxyType(
            {
                instance_id: self.context.seed_for_instance(instance_id)
                for instance_id in self.context.instance_ids
            }
        )

    def __post_init__(self) -> None:
        """Freeze copied fronts so published results remain trustworthy."""
        if not isinstance(self.context, EvaluationContext):
            raise ValueError("evaluation context is invalid")
        if not isinstance(self.candidate_id, str) or not self.candidate_id.strip():
            raise ValueError("candidate identity is required")
        if type(self.evaluations) is not int or self.evaluations < 0:
            raise ValueError("evaluations must be a non-negative integer")
        if not isinstance(self.status, str) or not self.status.strip():
            raise ValueError("evaluation status is required")
        fronts = _freeze_fronts(self.fronts)
        object.__setattr__(self, "fronts", fronts)
        details = _freeze_instance_results(self.instance_results, fronts)
        object.__setattr__(self, "instance_results", details)
        initial = _freeze_initial_populations(self.initial_populations, fronts)
        object.__setattr__(self, "initial_populations", initial)


def _freeze_fronts(
    fronts: Mapping[str, NDArray[np.float64]],
) -> Mapping[str, NDArray[np.float64]]:
    if not isinstance(fronts, Mapping):
        raise ValueError("evaluation fronts must be a mapping")
    return MappingProxyType(
        {instance_id: _readonly_front(front) for instance_id, front in fronts.items()}
    )


def _freeze_instance_results(
    values: Mapping[str, CandidateInstanceResult] | None,
    fronts: Mapping[str, NDArray[np.float64]],
) -> Mapping[str, CandidateInstanceResult] | None:
    if values is None:
        return None
    if not isinstance(values, Mapping) or set(values) != set(fronts):
        raise ValueError("instance results must match evaluated fronts")
    for instance, value in values.items():
        if not isinstance(value, CandidateInstanceResult):
            raise ValueError("instance result has an invalid type")
        if value.strong_non_dominated != len(np.unique(fronts[instance], axis=0)):
            raise ValueError("strong count must match the objective front")
    return MappingProxyType(dict(values))


def _readonly_front(front: NDArray[np.float64]) -> NDArray[np.float64]:
    array = np.array(front, dtype=np.float64, copy=True)
    array.setflags(write=False)
    return array


def _freeze_initial_populations(
    values: Mapping[str, InitialPopulationSnapshot] | None,
    fronts: Mapping[str, NDArray[np.float64]],
) -> Mapping[str, InitialPopulationSnapshot] | None:
    if values is None:
        return None
    if not isinstance(values, Mapping) or not set(values).issubset(fronts):
        raise ValueError("initial populations must belong to evaluated instances")
    if any(
        not isinstance(value, InitialPopulationSnapshot) for value in values.values()
    ):
        raise ValueError("initial population snapshot has an invalid type")
    return MappingProxyType(dict(values))


def validate_result(result: EvaluationResult) -> None:
    """Reject incomplete or dimensionally inconsistent scientific results."""
    if not isinstance(result.candidate_id, str) or not result.candidate_id:
        raise ValueError("candidate identity is required")
    if not result.context.context_id:
        raise ValueError("candidate and context identities are required")
    if not result.fronts or set(result.fronts) != set(result.context.instance_ids):
        raise ValueError("results must contain exactly the declared instances")
    if type(result.evaluations) is not int or result.evaluations < 0:
        raise ValueError("evaluations cannot be negative")
    if not isinstance(result.status, str) or result.status != "completed":
        raise ValueError("only completed candidates can be ranked")
    dimensions = set()
    for front in result.fronts.values():
        array = np.asarray(front, dtype=np.float64)
        if array.ndim != 2 or array.shape[0] == 0 or not np.isfinite(array).all():
            raise ValueError("fronts must be nonempty finite matrices")
        dimensions.add(array.shape[1])
    if len(dimensions) != 1:
        raise ValueError("all instance fronts must have the same objective count")
    if result.evaluations <= 0:
        raise ValueError("completed results require positive evaluations")
