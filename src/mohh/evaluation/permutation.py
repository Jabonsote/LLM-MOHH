"""Evaluate injected permutation operators through a selected MOEA runner."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Protocol

import numpy as np

from mohh.evaluation.contracts import (
    CandidateInstanceResult,
    EvaluationContext,
    EvaluationResult,
    InitialPopulationSnapshot,
)
from mohh.moea.contracts import MoeaResult
from mohh.operators.permutation import PairOperator
from mohh.problems.contracts import Problem

if TYPE_CHECKING:
    from mohh.ranking.models import RankingSnapshot


class MoeaRunner(Protocol):
    """Minimal adapter boundary required by candidate evaluation."""

    def __call__(
        self, operator: PairOperator, problem: Problem, seed: int
    ) -> MoeaResult: ...


def evaluate_permutation_operator(
    candidate_id: str,
    operator: PairOperator,
    instances: Mapping[str, Problem],
    context: EvaluationContext,
    run_moea: MoeaRunner,
) -> EvaluationResult:
    """Run one operator on every declared instance under one context."""
    if not instances or set(instances) != set(context.instance_ids):
        raise ValueError("instances must match the evaluation context")
    preflight = getattr(run_moea, "validate_instances", None)
    if callable(preflight):
        preflight(instances)
    fronts = {}
    instance_results = {}
    initial_populations = {}
    evaluations = 0
    try:
        for instance_id in context.instance_ids:
            seed = context.seed_for_instance(instance_id)
            instance_runner = getattr(run_moea, "for_instance", None)
            selected_runner = (
                instance_runner(instance_id, instances[instance_id])
                if callable(instance_runner)
                else run_moea
            )
            result = selected_runner(operator, instances[instance_id], seed)
            if result.status != "completed":
                raise RuntimeError(
                    f"MOEA evaluation for instance {instance_id!r} "
                    f"ended with status {result.status!r}"
                )
            if result.seed != seed:
                raise ValueError("MOEA result seed does not match the requested seed")
            fronts[instance_id] = result.front
            instance_results[instance_id] = CandidateInstanceResult(
                solutions=result.solutions,
                weak_non_dominated=len(result.solutions),
                unique_solutions=len(np.unique(result.solutions, axis=0)),
                strong_non_dominated=len(np.unique(result.front, axis=0)),
            )
            if (
                result.initial_population is not None
                and result.initial_objectives is not None
            ):
                initial_populations[instance_id] = InitialPopulationSnapshot(
                    result.initial_population, result.initial_objectives
                )
            evaluations += result.evaluations
    finally:
        close = getattr(operator, "close", None)
        if callable(close):
            close()
    return EvaluationResult(
        candidate_id,
        context,
        fronts,
        evaluations,
        instance_results=instance_results,
        initial_populations=initial_populations,
    )


def evaluate_permutation_cohort(
    candidates: Mapping[str, PairOperator],
    instances: Mapping[str, Problem],
    context: EvaluationContext,
    run_moea: MoeaRunner,
) -> RankingSnapshot:
    """Evaluate and rank candidates under one shared scientific context."""
    from mohh.ranking.original import rank_evaluations

    if not candidates:
        raise ValueError("candidate cohort must not be empty")
    results = tuple(
        evaluate_permutation_operator(
            candidate_id, operator, instances, context, run_moea
        )
        for candidate_id, operator in candidates.items()
    )
    return rank_evaluations(results)
