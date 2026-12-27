"""Typed callbacks and score validation shared by the LLaMEA core."""

import math
from collections.abc import Callable
from typing import TypeVar

from mohh.evaluation import EvaluationSubject
from mohh.search.llamea.errors import LLaMEAEvaluationError, classify_operator_failure
from mohh.search.llamea.feedback import FeedbackArtifact
from mohh.search.llamea.strategy import ProposalStrategyContext

Candidate = TypeVar("Candidate")
Generate = Callable[[Candidate, int], Candidate]
GenerateWithFeedback = Callable[[Candidate, int, FeedbackArtifact], Candidate]
GenerateWithContext = Callable[
    [Candidate, int, FeedbackArtifact, ProposalStrategyContext], Candidate
]
CandidateFingerprint = Callable[[Candidate], str]
EvaluateCohort = Callable[[tuple[EvaluationSubject[Candidate], ...]], tuple[float, ...]]
FeedbackFactory = Callable[[Candidate, float, int], FeedbackArtifact]


def validated_score(score: object, label: str = "LLaMEA evaluator") -> float:
    """Reject non-numeric and non-finite fitness values."""
    if isinstance(score, bool) or not isinstance(score, (int, float)):
        raise ValueError(f"{label} must be a finite numeric score")
    value = float(score)
    if not math.isfinite(value):
        raise ValueError(f"{label} must be a finite numeric score")
    return value


def candidate_fingerprint(
    fingerprint: CandidateFingerprint[Candidate], candidate: Candidate
) -> str:
    value = fingerprint(candidate)
    if not isinstance(value, str) or not value.strip():
        raise ValueError("candidate fingerprint must be a nonempty string")
    return value


def score_cohort(
    candidates: tuple[Candidate, ...],
    candidate_ids: tuple[str, ...],
    fingerprint: CandidateFingerprint[Candidate],
    evaluate: EvaluateCohort[Candidate],
) -> tuple[float, ...]:
    subjects = tuple(
        EvaluationSubject(
            candidate_id, candidate, candidate_fingerprint(fingerprint, candidate)
        )
        for candidate_id, candidate in zip(candidate_ids, candidates, strict=True)
    )
    try:
        scores = evaluate(subjects)
    except LLaMEAEvaluationError:
        raise
    except Exception as error:
        raise LLaMEAEvaluationError(
            candidate_ids,
            classify_operator_failure(error),
            getattr(error, "retryable", None),
        ) from error
    if len(scores) != len(candidates):
        raise ValueError("cohort evaluator must return one score per candidate")
    return tuple(validated_score(score) for score in scores)


def score_incumbent_and_proposal(
    incumbent: Candidate,
    incumbent_id: str,
    proposal: Candidate,
    proposal_id: str,
    fingerprint: CandidateFingerprint[Candidate],
    evaluate: EvaluateCohort[Candidate],
) -> tuple[float, float]:
    scores = score_cohort(
        (incumbent, proposal),
        (incumbent_id, proposal_id),
        fingerprint,
        evaluate,
    )
    if len(scores) != 2:
        raise ValueError("cohort evaluator must return one score per candidate")
    return scores[0], scores[1]
