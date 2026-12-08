"""Iteration loop and (1+1) acceptance transition for LLaMEA."""

from collections.abc import Callable

from mohh.search.llamea.contracts import (
    Candidate,
    CandidateFingerprint,
    EvaluateCohort,
    FeedbackFactory,
    Generate,
    GenerateWithContext,
    GenerateWithFeedback,
    score_incumbent_and_proposal,
)
from mohh.search.llamea.errors import InvalidProposalError
from mohh.search.llamea.feedback import add_repair_context
from mohh.search.llamea.generation import (
    create_feedback,
    create_proposal,
    validate_feedback_snapshot,
)
from mohh.search.llamea.loop_helpers import (
    _accept_or_reject,
    _restore_repair_context,
)
from mohh.search.llamea.models import LLaMEAConfig
from mohh.search.llamea.state import LLaMEASearchState
from mohh.search.llamea.strategy import build_proposal_context
from mohh.search.llamea.transitions import record_generation_failure

CheckpointObserver = Callable[[LLaMEASearchState[Candidate]], None]


def run_iterations(
    state: LLaMEASearchState[Candidate],
    stop_at: int,
    config: LLaMEAConfig,
    fingerprint: CandidateFingerprint[Candidate],
    evaluate: EvaluateCohort[Candidate],
    generate: Generate[Candidate],
    generate_with_feedback: GenerateWithFeedback[Candidate] | None,
    feedback_factory: FeedbackFactory[Candidate] | None,
    observer: CheckpointObserver[Candidate] | None,
    strategy_seed: int | None = None,
    generate_with_context: GenerateWithContext[Candidate] | None = None,
) -> LLaMEASearchState[Candidate]:
    for iteration in range(state.completed_iterations, stop_at):
        failures_this_iteration = sum(
            failure.iteration == iteration for failure in state.generation_failures
        )
        if any(
            failure.iteration == iteration and failure.retryable is False
            for failure in state.generation_failures
        ):
            raise RuntimeError("proposal generation failure is not retryable")
        if failures_this_iteration > config.generation_retries:
            raise RuntimeError("proposal generation retry budget is exhausted")
        artifact = create_feedback(
            feedback_factory,
            state.incumbent,
            state.incumbent_score,
            iteration,
            comparison_available=state.completed_iterations > 0,
        )
        artifact = _restore_repair_context(artifact, state, iteration)
        validate_feedback_snapshot(
            artifact,
            getattr(evaluate, "ranking_snapshot", None),
            state.incumbent_id,
        )
        context = (
            build_proposal_context(
                strategy_seed,
                iteration,
                state.incumbent_id,
                state.incumbent,
                fingerprint,
            )
            if strategy_seed is not None
            else None
        )
        while True:
            try:
                proposal = create_proposal(
                    generate,
                    generate_with_feedback,
                    generate_with_context,
                    state.incumbent,
                    iteration,
                    artifact,
                    context,
                )
                break
            except InvalidProposalError as error:
                state = record_generation_failure(
                    state,
                    evaluate,
                    error.stage,
                    error.cause_type,
                    generate_with_context or generate_with_feedback or generate,
                    error.request_id,
                    error.response_received,
                    error.retryable,
                )
                artifact = add_repair_context(
                    artifact,
                    error.stage,
                    error.cause_type,
                    response_received=error.response_received,
                )
                _notify_checkpoint(observer, state)
                failures_this_iteration += 1
                if (
                    error.retryable is False
                    or failures_this_iteration > config.generation_retries
                ):
                    raise
        scores = score_incumbent_and_proposal(
            state.incumbent,
            state.incumbent_id,
            proposal,
            f"llamea:proposal:{iteration + 1}",
            fingerprint,
            evaluate,
        )
        state = _accept_or_reject(
            state,
            proposal,
            f"llamea:proposal:{iteration + 1}",
            artifact,
            scores,
            config,
            fingerprint,
            evaluate,
            generate_with_context or generate_with_feedback or generate,
        )
        _notify_checkpoint(observer, state)
    return state


def _notify_checkpoint(
    observer: CheckpointObserver[Candidate] | None,
    state: LLaMEASearchState[Candidate],
) -> None:
    if observer is not None:
        observer(state)
