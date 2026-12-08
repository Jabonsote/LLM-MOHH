"""Validation of pending cohort identities."""

from mohh.evaluation import EvaluationSubject

from ._evaluation_types import Candidate


def validated_candidate_ids(
    cohort: tuple[EvaluationSubject[Candidate], ...],
) -> tuple[str, ...]:
    """Reject empty or duplicate candidate identities before evaluation."""
    if not cohort:
        raise ValueError("candidate cohort must not be empty")
    candidate_ids = tuple(subject.candidate_id for subject in cohort)
    if len(set(candidate_ids)) != len(candidate_ids):
        raise ValueError("candidate identities must be unique in a cohort")
    return candidate_ids
