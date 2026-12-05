"""Bridge persisted MOEA checkpoints to final-evaluation observations."""

from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Mapping

from mohh.evaluation.final import FinalObservation
from mohh.evaluation.final_budget_evidence import validate_final_budget_evidence
from mohh.moea.checkpoints import MoeaCheckpoint


class FinalCheckpointStatus(StrEnum):
    """Availability of one requested budget in a final-evaluation run."""

    CAPTURED = "captured"
    NOT_CAPTURED = "not_captured"


@dataclass(frozen=True)
class FinalCheckpointState:
    """Preserve a budget label and its actual capture status."""

    budget_id: str
    requested_evaluations: int
    status: FinalCheckpointStatus
    actual_evaluations: int | None
    completed_generations: int | None


@dataclass(frozen=True)
class FinalCheckpointBatch:
    """Partial observations and explicit status for every requested budget."""

    observations: tuple[FinalObservation, ...]
    states: tuple[FinalCheckpointState, ...]

    @property
    def complete(self) -> bool:
        """Whether every requested checkpoint was captured."""
        return all(
            state.status is FinalCheckpointStatus.CAPTURED for state in self.states
        )

    @property
    def missing(self) -> tuple[FinalCheckpointState, ...]:
        """Requested budgets that did not produce a usable checkpoint."""
        return tuple(
            state
            for state in self.states
            if state.status is FinalCheckpointStatus.NOT_CAPTURED
        )


def checkpoint_batch_from_results(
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
        captured = checkpoint is not None and checkpoint.captured
        captured_checkpoint = checkpoint if captured else None
        states.append(
            FinalCheckpointState(
                budget_id=budget_id,
                requested_evaluations=requested_budget,
                status=(
                    FinalCheckpointStatus.CAPTURED
                    if captured
                    else FinalCheckpointStatus.NOT_CAPTURED
                ),
                actual_evaluations=(
                    captured_checkpoint.actual_evaluations
                    if captured_checkpoint is not None
                    else None
                ),
                completed_generations=(
                    captured_checkpoint.completed_generations
                    if captured_checkpoint is not None
                    else None
                ),
            )
        )
        if captured_checkpoint is not None:
            observations.append(
                _observation_at_checkpoint(template, budget_id, captured_checkpoint)
            )

    validate_final_budget_evidence(observations)
    return FinalCheckpointBatch(tuple(observations), tuple(states))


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


def _validate_budget_ids(budget_ids: Mapping[int, str]) -> None:
    if any(type(budget) is not int or budget < 1 for budget in budget_ids):
        raise ValueError("requested evaluation budgets must be positive integers")
    if any(
        not isinstance(value, str) or not value.strip() for value in budget_ids.values()
    ):
        raise ValueError("budget IDs must be non-empty strings")
    if len(set(budget_ids.values())) != len(budget_ids):
        raise ValueError("budget IDs must be unique within a run")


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
