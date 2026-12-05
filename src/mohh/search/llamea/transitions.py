"""State transitions and checkpoint boundaries for LLaMEA search."""

from collections.abc import Callable
from typing import TypeVar

from mohh.search.llamea.contracts import (
    CandidateFingerprint,
    EvaluateCohort,
    candidate_fingerprint,
    score_cohort,
)
from mohh.search.llamea.feedback import FeedbackArtifact
from mohh.search.llamea.generation import snapshot_generator
from mohh.search.llamea.models import LLaMEAConfig
from mohh.search.llamea.resume import evaluator_snapshot
from mohh.search.llamea.state import LLaMEASearchState

Candidate = TypeVar("Candidate")


def initial_state(
    initial: Candidate,
    config: LLaMEAConfig,
    fingerprint: CandidateFingerprint[Candidate],
    evaluate: EvaluateCohort[Candidate],
    generate: Callable[..., object],
) -> LLaMEASearchState[Candidate]:
    identity = candidate_fingerprint(fingerprint, initial)
    score = score_cohort((initial,), ("llamea:initial",), fingerprint, evaluate)[0]
    return LLaMEASearchState(
        config.iterations,
        config.accept_equal,
        initial,
        identity,
        0,
        initial,
        "llamea:initial",
        score,
        (identity,),
        (score,),
        (),
        (),
        (),
        evaluator_snapshot(evaluate),
        snapshot_generator(generate),
    )


def advance_state(
    state: LLaMEASearchState[Candidate],
    proposal: Candidate,
    artifact: FeedbackArtifact,
    accepted: bool,
    incumbent: Candidate,
    incumbent_id: str,
    score: float,
    fingerprint: CandidateFingerprint[Candidate],
    evaluate: EvaluateCohort[Candidate],
    generate: Callable[..., object],
) -> LLaMEASearchState[Candidate]:
    return LLaMEASearchState(
        state.target_iterations,
        state.accept_equal,
        state.initial_candidate,
        state.initial_fingerprint,
        state.completed_iterations + 1,
        incumbent,
        incumbent_id,
        score,
        (*state.candidate_fingerprints, candidate_fingerprint(fingerprint, proposal)),
        (*state.scores, score),
        (*state.accepted, accepted),
        (*state.proposals, proposal),
        (*state.feedback, artifact),
        evaluator_snapshot(evaluate),
        snapshot_generator(generate),
    )
