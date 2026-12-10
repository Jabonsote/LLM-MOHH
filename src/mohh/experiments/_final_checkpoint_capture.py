"""Construct final-evaluation checkpoint batches from MOEA checkpoints."""

from collections.abc import Mapping
from dataclasses import replace

from mohh.evaluation.final import FinalObservation
from mohh.evaluation.final_budget_evidence import validate_final_budget_evidence
from mohh.moea.checkpoints import MoeaCheckpoint

from ._final_checkpoint_models import (
    FinalCheckpointBatch,
    FinalCheckpointState,
    FinalCheckpointStatus,
)


def build_batch(
    template: FinalObservation,
    budget_ids: Mapping[int, str],
    checkpoints: tuple[MoeaCheckpoint, ...],
) -> FinalCheckpointBatch:
    """Build all available observations without discarding unavailable budgets."""
    by_budget = {item.requested_evaluations: item for item in checkpoints}
    if len(by_budget) != len(checkpoints):
        raise ValueError("checkpoint budgets must be unique")
    _validate_budget_ids(budget_ids)

    observations = []
    states = []
    for requested_budget, budget_id in sorted(budget_ids.items()):
        checkpoint = by_budget.get(requested_budget)
        if checkpoint is not None and checkpoint.captured:
            observations.append(
                _observation_at_checkpoint(template, budget_id, checkpoint)
            )
            states.append(_captured_state(budget_id, requested_budget, checkpoint))
        else:
            states.append(_missing_state(budget_id, requested_budget))

    validate_final_budget_evidence(observations)
    return FinalCheckpointBatch(tuple(observations), tuple(states))


def _validate_budget_ids(budget_ids: Mapping[int, str]) -> None:
    if any(type(budget) is not int or budget < 1 for budget in budget_ids):
        raise ValueError("requested evaluation budgets must be positive integers")
    if any(
        not isinstance(value, str) or not value.strip() for value in budget_ids.values()
    ):
        raise ValueError("budget IDs must be non-empty strings")
    if len(set(budget_ids.values())) != len(budget_ids):
        raise ValueError("budget IDs must be unique within a run")


def _captured_state(
    budget_id: str, requested_budget: int, checkpoint: MoeaCheckpoint
) -> FinalCheckpointState:
    assert checkpoint.actual_evaluations is not None
    assert checkpoint.completed_generations is not None
    return FinalCheckpointState(
        budget_id=budget_id,
        requested_evaluations=requested_budget,
        status=FinalCheckpointStatus.CAPTURED,
        actual_evaluations=checkpoint.actual_evaluations,
        completed_generations=checkpoint.completed_generations,
    )


def _missing_state(budget_id: str, requested_budget: int) -> FinalCheckpointState:
    return FinalCheckpointState(
        budget_id=budget_id,
        requested_evaluations=requested_budget,
        status=FinalCheckpointStatus.NOT_CAPTURED,
        actual_evaluations=None,
        completed_generations=None,
    )


def _observation_at_checkpoint(
    template: FinalObservation, budget_id: str, checkpoint: MoeaCheckpoint
) -> FinalObservation:
    assert checkpoint.front is not None
    assert checkpoint.actual_evaluations is not None
    assert checkpoint.completed_generations is not None
    assert checkpoint.population_size is not None
    return replace(
        template,
        budget_id=budget_id,
        front=checkpoint.front,
        objective_evaluations=checkpoint.actual_evaluations,
        completed_generations=checkpoint.completed_generations,
        population_size=checkpoint.population_size,
        requested_evaluations=checkpoint.requested_evaluations,
        checkpoint_generation=checkpoint.generation,
    )
