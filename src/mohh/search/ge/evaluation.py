"""Shared scientific evaluator for mapped GE individuals."""

from collections.abc import Mapping

from mohh.evaluation import EvaluationContext, evaluate_permutation_cohort
from mohh.evaluation.permutation import MoeaRunner
from mohh.grammar import interpret_permutation
from mohh.operators.primitives import PrimitiveRegistry
from mohh.problems.contracts import Problem
from mohh.search.ge.core import Individual


def evaluate_population(
    population: tuple[Individual, ...],
    instances: Mapping[str, Problem],
    context: EvaluationContext,
    run_moea: MoeaRunner,
    registry: PrimitiveRegistry | None = None,
) -> tuple[float, ...]:
    """Map, execute and rank one independent cohort under a shared context.

    Use ``HistoricalPermutationEvaluator`` for multi-generation GE so old and
    new candidates receive scores from the same accumulated ranking state.
    """
    if any(individual.mapping.invalid for individual in population):
        reasons = sorted(
            {
                individual.mapping.failure_reason or "UNKNOWN"
                for individual in population
                if individual.mapping.invalid
            }
        )
        raise ValueError(f"GE cohort contains invalid mappings: {', '.join(reasons)}")
    candidates = {
        str(index): interpret_permutation(
            individual.mapping.phenotype, registry
        ).implementation
        for index, individual in enumerate(population)
    }
    snapshot = evaluate_permutation_cohort(
        candidates,
        instances,
        context,
        run_moea,
    )
    return tuple(snapshot.fitness[str(index)] for index in range(len(population)))
