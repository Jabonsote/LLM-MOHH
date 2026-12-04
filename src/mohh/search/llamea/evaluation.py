"""Factories connecting LLaMEA candidates to shared scientific evaluation."""

from collections.abc import Callable, Mapping
from typing import TypeVar

from mohh.evaluation import EvaluationContext, evaluate_permutation_cohort
from mohh.evaluation.permutation import MoeaRunner
from mohh.operators.permutation import PairOperator
from mohh.problems.contracts import Problem

Candidate = TypeVar("Candidate")
OperatorParser = Callable[[Candidate], PairOperator]


def permutation_cohort_evaluator(
    parse: OperatorParser[Candidate],
    instances: Mapping[str, Problem],
    context: EvaluationContext,
    run_moea: MoeaRunner,
) -> Callable[[tuple[Candidate, ...]], tuple[float, ...]]:
    """Build a LLaMEA scorer using shared permutation evaluation."""

    def evaluate(candidates: tuple[Candidate, ...]) -> tuple[float, ...]:
        if not candidates:
            raise ValueError("candidate cohort must not be empty")
        operators = {
            str(index): parse(candidate) for index, candidate in enumerate(candidates)
        }
        snapshot = evaluate_permutation_cohort(operators, instances, context, run_moea)
        return tuple(snapshot.fitness[str(index)] for index in range(len(candidates)))

    return evaluate
