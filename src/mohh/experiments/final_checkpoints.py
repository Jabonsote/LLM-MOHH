"""Bridge persisted MOEA checkpoints to final-evaluation observations."""

from collections.abc import Mapping

from mohh.evaluation.final import FinalObservation
from mohh.moea.checkpoints import MoeaCheckpoint

from ._final_checkpoint_capture import build_batch
from ._final_checkpoint_models import (
    FinalCheckpointBatch,
    FinalCheckpointState,
    FinalCheckpointStatus,
)

__all__ = [
    "FinalCheckpointBatch",
    "FinalCheckpointState",
    "FinalCheckpointStatus",
    "checkpoint_batch_from_results",
    "observations_from_checkpoints",
]


def checkpoint_batch_from_results(
    template: FinalObservation,
    budget_ids: Mapping[int, str],
    checkpoints: tuple[MoeaCheckpoint, ...],
) -> FinalCheckpointBatch:
    """Build all available observations without discarding unavailable budgets."""
    return build_batch(template, budget_ids, checkpoints)


def observations_from_checkpoints(
    template: FinalObservation,
    budget_ids: Mapping[int, str],
    checkpoints: tuple[MoeaCheckpoint, ...],
) -> tuple[FinalObservation, ...]:
    """Strict compatibility API: require a captured observation per budget."""
    batch = checkpoint_batch_from_results(template, budget_ids, checkpoints)
    if not batch.complete:
        missing = next(
            state.requested_evaluations
            for state in batch.states
            if state.status is FinalCheckpointStatus.NOT_CAPTURED
        )
        raise ValueError(f"requested checkpoint {missing} was not captured")
    return batch.observations
