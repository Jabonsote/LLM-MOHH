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
from mohh.search.llamea.history_trace import append_trace
from mohh.search.llamea.models import LLaMEAConfig
from mohh.search.llamea.resume import evaluator_snapshot
from mohh.search.llamea.state import (
    LLaMEASearchState,
    ProposalGenerationFailure,
)

Candidate = TypeVar("Candidate")


def initial_state(
    initial: Candidate,
    config: LLaMEAConfig,
    fingerprint: CandidateFingerprint[Candidate],
    evaluate: EvaluateCohort[Candidate],
    generate: Callable[..., object],
    strategy_seed: int | None = None,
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
        config.generation_retries,
        (),
        strategy_seed,
        (),
        score,
        0,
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
        append_trace(
            state.candidate_fingerprints, candidate_fingerprint(fingerprint, proposal)
        ),
        append_trace(state.scores, score),
        append_trace(state.accepted, accepted),
        append_trace(state.proposals, proposal),
        append_trace(state.feedback, artifact),
        evaluator_snapshot(evaluate),
        snapshot_generator(generate),
        state.generation_retries,
        state.generation_failures,
        state.proposal_strategy_seed,
        state.operator_families,
        min(state.best_score, score),
        (
            state.completed_iterations + 1
            if score < state.best_score
            else state.best_iteration
        ),
    )


def record_generation_failure(
    state: LLaMEASearchState[Candidate],
    evaluate: EvaluateCohort[Candidate],
    stage: str,
    cause_type: str,
    generate: Callable[..., object],
    request_id: str | None = None,
    response_received: bool = False,
    retryable: bool | None = None,
) -> LLaMEASearchState[Candidate]:
    """Persist a failed proposal attempt without changing scientific scores."""
    retry = len(state.current_failures(state.completed_iterations))
    failure = ProposalGenerationFailure(
        state.completed_iterations,
        retry,
        stage,
        cause_type,
        request_id,
        response_received,
        retryable,
    )
    return LLaMEASearchState(
        state.target_iterations,
        state.accept_equal,
        state.initial_candidate,
        state.initial_fingerprint,
        state.completed_iterations,
        state.incumbent,
        state.incumbent_id,
        state.incumbent_score,
        state.candidate_fingerprints,
        state.scores,
        state.accepted,
        state.proposals,
        state.feedback,
        evaluator_snapshot(evaluate),
        snapshot_generator(generate),
        state.generation_retries,
        (*state.generation_failures, failure),
        state.proposal_strategy_seed,
        state.operator_families,
        state.best_score,
        state.best_iteration,
    )
