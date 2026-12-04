"""Evaluate injected permutation operators through a selected MOEA adapter."""

from collections.abc import Mapping

from mohh.adapters.pymoo_crossover import PermutationCrossover
from mohh.adapters.pymoo_problem import PymooProblem
from mohh.evaluation.contracts import EvaluationContext, EvaluationResult
from mohh.moea.moead import MoeadAdapter, MoeadConfig
from mohh.moea.mutation import NoMutation
from mohh.operators.permutation import PairOperator
from mohh.problems.contracts import Problem


def evaluate_permutation_operator(
    candidate_id: str,
    operator: PairOperator,
    instances: Mapping[str, Problem],
    context: EvaluationContext,
    config: MoeadConfig,
) -> EvaluationResult:
    """Run one operator on every declared instance under one context."""
    if not instances or set(instances) != set(context.instance_ids):
        raise ValueError("instances must match the evaluation context")
    fronts = {}
    evaluations = 0
    for offset, instance_id in enumerate(context.instance_ids):
        problem = PymooProblem(instances[instance_id])
        result = MoeadAdapter(PermutationCrossover(operator), NoMutation()).run(
            problem, config, context.seed + offset
        )
        fronts[instance_id] = result.front
        evaluations += result.evaluations
    return EvaluationResult(candidate_id, context, fronts, evaluations)
