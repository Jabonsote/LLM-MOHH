"""Fitness application and objective-evaluation accounting for GE."""

import math

from mohh.search.ge.contracts import Evaluator
from mohh.search.ge.core import Individual

__all__ = ["_evaluate", "_objective_evaluations"]


def _evaluate(
    population: tuple[Individual, ...], evaluate: Evaluator
) -> tuple[tuple[Individual, ...], int]:
    values = evaluate(population)
    if len(values) != len(population):
        raise ValueError("evaluator must return one fitness per individual")
    evaluated = tuple(
        Individual(
            item.genome,
            item.mapping,
            float(value),
            item.codon_values,
            item.candidate_id,
        )
        for item, value in zip(population, values, strict=True)
    )
    if any(
        item.fitness is None or not math.isfinite(item.fitness) for item in evaluated
    ):
        raise ValueError("evaluator must return finite fitness values")
    return evaluated, len(evaluated)


def _objective_evaluations(evaluate: Evaluator) -> int | None:
    count = getattr(evaluate, "objective_evaluations", None)
    if count is None:
        return None
    if type(count) is not int or count < 0:
        raise ValueError("evaluator objective evaluations must be non-negative")
    return count
