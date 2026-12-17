"""Evaluate one cohort subject against a permutation operator."""

from collections.abc import Mapping

from mohh.evaluation import (
    EvaluationContext,
    EvaluationResult,
    EvaluationSubject,
)
from mohh.evaluation.permutation import MoeaRunner, evaluate_permutation_operator
from mohh.problems.contracts import Problem

from ._evaluation_types import Candidate, OperatorParser


def evaluate_subject(
    subject: EvaluationSubject[Candidate],
    parse: OperatorParser[Candidate],
    instances: Mapping[str, Problem],
    context: EvaluationContext,
    run_moea: MoeaRunner,
    progress_path: str | None = None,
) -> EvaluationResult:
    """Parse the subject's candidate and run one permutation MOEA."""
    return evaluate_permutation_operator(
        subject.candidate_id,
        parse(subject.candidate),
        instances,
        context,
        run_moea,
        progress_path=progress_path,
    )
