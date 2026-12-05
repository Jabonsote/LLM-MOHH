"""Bridge persisted MOEA checkpoints to final-evaluation observations."""

from dataclasses import replace
from typing import Mapping

from mohh.evaluation.final import FinalObservation
from mohh.evaluation.final_observation_validation import validate_final_budget_evidence
from mohh.moea.checkpoints import MoeaCheckpoint


def observations_from_checkpoints(
    template: FinalObservation,
    budget_ids: Mapping[int, str],
    checkpoints: tuple[MoeaCheckpoint, ...],
) -> tuple[FinalObservation, ...]:
    """Expand one run identity into one observation per captured budget."""
    by_budget = {item.requested_evaluations: item for item in checkpoints}
    if len(by_budget) != len(checkpoints):
        raise ValueError("checkpoint budgets must be unique")
    if any(type(budget) is not int or budget < 1 for budget in budget_ids):
        raise ValueError("requested evaluation budgets must be positive integers")
    if any(
        not isinstance(value, str) or not value.strip() for value in budget_ids.values()
    ):
        raise ValueError("budget IDs must be non-empty strings")
    if len(set(budget_ids.values())) != len(budget_ids):
        raise ValueError("budget IDs must be unique within a run")

    observations = []
    for requested_budget, budget_id in sorted(budget_ids.items()):
        checkpoint = by_budget.get(requested_budget)
        if checkpoint is None or not checkpoint.captured:
            raise ValueError(
                f"requested checkpoint {requested_budget} was not captured"
            )
        assert checkpoint.front is not None
        assert checkpoint.actual_evaluations is not None
        assert checkpoint.completed_generations is not None
        assert checkpoint.population_size is not None
        observations.append(
            replace(
                template,
                budget_id=budget_id,
                front=checkpoint.front,
                objective_evaluations=checkpoint.actual_evaluations,
                completed_generations=checkpoint.completed_generations,
                population_size=checkpoint.population_size,
                requested_evaluations=checkpoint.requested_evaluations,
                checkpoint_generation=checkpoint.generation,
            )
        )
    validate_final_budget_evidence(observations)
    return tuple(observations)
