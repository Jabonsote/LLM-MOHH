"""Resolve persisted GE evaluator artifacts by identity."""

from collections.abc import Mapping

from mohh.evaluation import EvaluationContext
from mohh.evaluation.contracts import (
    CandidateInstanceResult,
    InitialPopulationSnapshot,
)

from .evaluator_checkpoint import decode_state


def resolve_candidate_instance_result(
    state: Mapping[str, object],
    context: EvaluationContext,
    candidate_id: str,
    instance_id: str,
) -> CandidateInstanceResult:
    """Resolve one exact decision set and its counts from persisted GE state."""
    if not isinstance(candidate_id, str) or not candidate_id.strip():
        raise ValueError("candidate identity is required")
    if instance_id not in context.instance_ids:
        raise ValueError("instance identity is outside the evaluator context")
    _, _, _, results, _, _, _ = decode_state(state, context)
    try:
        return results[candidate_id][instance_id]
    except KeyError as error:
        raise ValueError("candidate-instance result is unavailable") from error


def resolve_initial_population(
    state: Mapping[str, object], context: EvaluationContext, instance_id: str
) -> InitialPopulationSnapshot:
    """Resolve the single shared initial MOEA population for an instance."""
    if instance_id not in context.instance_ids:
        raise ValueError("instance identity is outside the evaluator context")
    *_, initial_populations, _, _ = decode_state(state, context)
    try:
        return initial_populations[instance_id]
    except KeyError as error:
        raise ValueError("initial population snapshot is unavailable") from error
