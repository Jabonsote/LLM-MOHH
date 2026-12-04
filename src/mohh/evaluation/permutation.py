"""Evaluate injected permutation operators through a selected MOEA runner."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Protocol

from mohh.evaluation.contracts import EvaluationContext, EvaluationResult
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
    fronts = {}
    evaluations = 0
    for offset, instance_id in enumerate(context.instance_ids):
        seed = context.seed + offset
        result = run_moea(operator, instances[instance_id], seed)
        if result.status != "completed":
            raise RuntimeError(
                f"MOEA evaluation for instance {instance_id!r} "
                f"ended with status {result.status!r}"
            )
        if result.seed != seed:
            raise ValueError("MOEA result seed does not match the requested seed")
        fronts[instance_id] = result.front
        evaluations += result.evaluations
    return EvaluationResult(candidate_id, context, fronts, evaluations)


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
