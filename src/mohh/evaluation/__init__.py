"""Shared evaluation contracts for search strategies."""

from mohh.evaluation.contracts import EvaluationContext, EvaluationResult
from mohh.evaluation.cooperative import CooperativeEvaluation, evaluate_cooperative
from mohh.evaluation.pending import evaluate_pending
from mohh.evaluation.permutation import (
    evaluate_permutation_cohort,
    evaluate_permutation_operator,
)

__all__ = [
    "EvaluationContext",
    "EvaluationResult",
    "evaluate_pending",
    "evaluate_permutation_operator",
    "evaluate_permutation_cohort",
    "CooperativeEvaluation",
    "evaluate_cooperative",
]
