"""Input validation for the single-context ranking pipeline."""

from collections.abc import Mapping

import numpy as np
from numpy.typing import NDArray

from mohh.evaluation.contracts import (
    EvaluationContext,
    EvaluationResult,
    validate_result,
)
from mohh.ranking.models import validate_candidate_ids


def candidate_ids(
    candidate_fronts: Mapping[str, NDArray[np.float64]],
) -> tuple[str, ...]:
    """Require a nonempty cohort of unique, nonempty candidate identities."""
    if not candidate_fronts:
        raise ValueError("candidate cohort must not be empty")
    identities = tuple(candidate_fronts)
    validate_candidate_ids(identities)
    if any(
        not isinstance(candidate, str) or not candidate for candidate in identities
    ):
        raise ValueError("candidate identities must be nonempty strings")
    return identities


def validated_fronts(
    candidate_fronts: Mapping[str, NDArray[np.float64]],
    identities: tuple[str, ...],
) -> list[NDArray[np.float64]]:
    """Validate fronts and require one shared objective count."""
    fronts = [front(candidate_fronts[candidate]) for candidate in identities]
    if len({item.shape[1] for item in fronts}) != 1:
        raise ValueError("candidate fronts must have matching objective counts")
    return fronts


def validated_results(
    results: tuple[EvaluationResult, ...],
) -> tuple[EvaluationContext, tuple[str, ...]]:
    """Require a nonempty cohort evaluated under one shared context."""
    if not results:
        raise ValueError("evaluation cohort must not be empty")
    for result in results:
        validate_result(result)
    context = results[0].context
    if any(result.context != context for result in results):
        raise ValueError("ranking requires one shared evaluation context")
    identities = tuple(result.candidate_id for result in results)
    if len(set(identities)) != len(identities):
        raise ValueError("candidate identities must be unique")
    return context, identities


def front(values: NDArray[np.float64]) -> NDArray[np.float64]:
    """Coerce a candidate front to a finite nonempty float matrix."""
    result = np.asarray(values, dtype=np.float64)
    if result.ndim != 2 or result.shape[0] == 0:
        raise ValueError("candidate fronts must be nonempty matrices")
    if not np.isfinite(result).all():
        raise ValueError("candidate fronts must be finite")
    return result
