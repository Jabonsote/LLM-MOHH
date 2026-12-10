"""Checkpoint validation shared by LLaMEA cohort evaluator operations."""

from collections.abc import Mapping

from mohh.evaluation import EvaluationContext
from mohh.evaluation.initial_population_plan import InitialPopulationPlan
from mohh.evaluation.permutation import MoeaRunner
from mohh.search.llamea.evaluation_state import (
    RestoredEvaluationState,
    restore_evaluator_state,
    validate_search_checkpoint,
)
from mohh.search.llamea.initial_population_validation import validate_plan_snapshots


def validate_cohort_population_plan(
    plan: InitialPopulationPlan | None,
    run_moea: MoeaRunner,
    context: EvaluationContext,
) -> None:
    """Require a population plan consistent with the search split and context."""
    if plan is None:
        return
    if (
        plan.split not in {"train", "synthetic"}
        or getattr(run_moea, "search_split", None) != plan.split
    ):
        raise ValueError("LLaMEA population plan must match the training split")
    if plan.seed != context.seed or set(plan.cohorts) != set(context.instance_ids):
        raise ValueError("initial population plan does not match LLaMEA context")


def restore_validated_state(
    context: EvaluationContext,
    state: Mapping[str, object],
    run_moea: MoeaRunner,
    plan: InitialPopulationPlan | None,
) -> RestoredEvaluationState:
    """Restore state only when plan identity and snapshots still agree."""
    restored = restore_evaluator_state(context, state)
    if restored.population_plan_id != getattr(run_moea, "population_plan_id", None):
        raise ValueError("LLaMEA checkpoint population plan does not match")
    if plan is not None:
        validate_plan_snapshots(plan.cohorts, restored.initial_populations)
    return restored


def validate_search_checkpoint_state(
    context: EvaluationContext,
    run_moea: MoeaRunner,
    plan: InitialPopulationPlan | None,
    state: Mapping[str, object],
    candidate_fingerprints: Mapping[str, str],
    active_cohort: tuple[str, ...],
    incumbent_id: str,
    incumbent_score: float,
) -> None:
    """Validate cross-component checkpoint invariants without mutation."""
    restored = restore_validated_state(context, state, run_moea, plan)
    validate_search_checkpoint(
        restored,
        candidate_fingerprints,
        active_cohort,
        incumbent_id,
        incumbent_score,
    )
