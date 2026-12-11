"""Joint scoring and deterministic selection of LLaMEA starting priors."""

from dataclasses import dataclass
from typing import Generic, TypeVar

from mohh.search.llamea.contracts import (
    CandidateFingerprint,
    EvaluateCohort,
    candidate_fingerprint,
    score_cohort,
)

Candidate = TypeVar("Candidate")


@dataclass(frozen=True)
class PriorCandidate(Generic[Candidate]):
    """A named starting candidate offered to prior screening.

    The identifier must be nonempty and unique within a screening cohort,
    since it is what the persisted screening records refer to.
    """

    candidate_id: str
    candidate: Candidate

    def __post_init__(self) -> None:
        if not isinstance(self.candidate_id, str) or not self.candidate_id.strip():
            raise ValueError("prior candidate ID must be nonempty")


@dataclass(frozen=True)
class PriorEvaluation:
    """One prior's joint score, kept together with its identity for auditing."""

    candidate_id: str
    fingerprint: str
    score: float


@dataclass(frozen=True)
class PriorScreening(Generic[Candidate]):
    """Outcome of scoring all priors in one cohort.

    ``selected_candidate`` is the lowest-scoring prior together with its
    identifier and fingerprint; ``snapshot_id`` identifies the evaluator
    ranking snapshot the scores belong to, and ``evaluations`` lists every
    prior in input order.
    """

    selected_candidate: Candidate
    selected_candidate_id: str
    selected_fingerprint: str
    snapshot_id: str | None
    evaluations: tuple[PriorEvaluation, ...]


def screen_prior_candidates(
    candidates: tuple[PriorCandidate[Candidate], ...],
    fingerprint: CandidateFingerprint[Candidate],
    evaluate: EvaluateCohort[Candidate],
) -> PriorScreening[Candidate]:
    """Score all priors in one cohort and select the lowest-scoring candidate."""
    if len(candidates) < 2:
        raise ValueError("prior screening requires at least two candidates")
    candidate_ids = tuple(item.candidate_id for item in candidates)
    if len(set(candidate_ids)) != len(candidate_ids):
        raise ValueError("prior candidate IDs must be unique")
    fingerprints = tuple(
        candidate_fingerprint(fingerprint, item.candidate) for item in candidates
    )
    if len(set(fingerprints)) != len(fingerprints):
        raise ValueError("prior candidate contents must be unique")
    scores = score_cohort(
        tuple(item.candidate for item in candidates),
        candidate_ids,
        fingerprint,
        evaluate,
    )
    selected_index = min(range(len(scores)), key=scores.__getitem__)
    selected_candidate = candidates[selected_index]
    snapshot = getattr(evaluate, "ranking_snapshot", None)
    snapshot_id = getattr(snapshot, "snapshot_id", None)
    if snapshot_id is not None and (
        not isinstance(snapshot_id, str) or not snapshot_id.strip()
    ):
        raise ValueError("prior screening snapshot ID must be nonempty")
    records = tuple(
        PriorEvaluation(candidate_id, identity, score)
        for candidate_id, identity, score in zip(
            candidate_ids, fingerprints, scores, strict=True
        )
    )
    return PriorScreening(
        selected_candidate.candidate,
        selected_candidate.candidate_id,
        fingerprints[selected_index],
        snapshot_id,
        records,
    )
