"""Shared scientific evaluator for mapped GE individuals."""

from collections.abc import Mapping

from mohh.evaluation import EvaluationContext, EvaluationResult
from mohh.evaluation.permutation import MoeaRunner, evaluate_permutation_operator
from mohh.grammar import interpret_permutation
from mohh.operators.primitives import PrimitiveRegistry
from mohh.problems.contracts import Problem
from mohh.ranking.original import rank_evaluations
from mohh.search.ge.core import Individual


def evaluate_population(
    population: tuple[Individual, ...],
    instances: Mapping[str, Problem],
    context: EvaluationContext,
    run_moea: MoeaRunner,
    registry: PrimitiveRegistry | None = None,
) -> tuple[float, ...]:
    """Map, execute and rank one GE cohort under a shared context."""
    results = tuple(
        _evaluate_individual(index, individual, instances, context, run_moea, registry)
        for index, individual in enumerate(population)
    )
    snapshot = rank_evaluations(results)
    return tuple(snapshot.fitness[str(index)] for index in range(len(results)))


def _evaluate_individual(
    index: int,
    individual: Individual,
    instances: Mapping[str, Problem],
    context: EvaluationContext,
    run_moea: MoeaRunner,
    registry: PrimitiveRegistry | None,
) -> EvaluationResult:
    primitive = interpret_permutation(individual.mapping.phenotype, registry)
    return evaluate_permutation_operator(
        str(index), primitive.implementation, instances, context, run_moea
    )
