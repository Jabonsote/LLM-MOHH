"""Retry-bounded proposal generation with repair feedback."""

from collections.abc import Callable
from time import sleep

from mohh.search.llamea.contracts import (
    Candidate,
    EvaluateCohort,
    Generate,
    GenerateWithContext,
    GenerateWithFeedback,
)
from mohh.search.llamea.errors import InvalidProposalError
from mohh.search.llamea.feedback import FeedbackArtifact, add_repair_context
from mohh.search.llamea.generation import create_proposal
from mohh.search.llamea.models import LLaMEAConfig
from mohh.search.llamea.state import LLaMEASearchState, ProposalGenerationFailure
from mohh.search.llamea.strategy import ProposalStrategyContext
from mohh.search.llamea.transitions import record_generation_failure

CheckpointObserver = Callable[[LLaMEASearchState[Candidate]], None]


def ensure_retry_budget(
    state: LLaMEASearchState[Candidate], iteration: int, config: LLaMEAConfig
) -> None:
    """Stop before an iteration whose failures cannot be retried."""
    failures = _proposal_generation_failures(state, iteration)
    if any(failure.retryable is False for failure in failures):
        raise RuntimeError("proposal generation failure is not retryable")
    if (
        config.generation_retries is not None
        and len(failures) > config.generation_retries
    ):
        raise RuntimeError("proposal generation retry budget is exhausted")


def _proposal_generation_failures(
    state: LLaMEASearchState[Candidate], iteration: int
) -> tuple[ProposalGenerationFailure, ...]:
    """Count every failed attempt so infrastructure faults cannot loop forever."""
    infrastructure = {
        "BrokenPipeError",
        "ConnectionError",
        "ConnectionRefusedError",
        "ConnectionResetError",
        "OSError",
        "TimeoutError",
    }
    repairable_runtime = {
        "CircuitBreaker",
        "SandboxedOperatorError",
        "SandboxUnavailable",
        "SandboxTimeout",
    }
    return tuple(
        failure
        for failure in state.current_failures(iteration)
        if (
            failure.stage == "evaluation"
            and failure.cause_type in infrastructure
        )
        or (
            failure.stage != "evaluation"
            and failure.cause_type not in repairable_runtime
        )
    )


def generate_proposal_with_retries(
    state: LLaMEASearchState[Candidate],
    evaluate: EvaluateCohort[Candidate],
    iteration: int,
    artifact: FeedbackArtifact,
    config: LLaMEAConfig,
    generate: Generate[Candidate],
    generate_with_feedback: GenerateWithFeedback[Candidate] | None,
    generate_with_context: GenerateWithContext[Candidate] | None,
    context: ProposalStrategyContext | None,
    observer: CheckpointObserver[Candidate] | None,
    is_duplicate: Callable[[Candidate], bool] | None = None,
) -> tuple[LLaMEASearchState[Candidate], Candidate, FeedbackArtifact]:
    """Generate one proposal, repairing feedback after each invalid attempt."""
    failures = len(_proposal_generation_failures(state, iteration))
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
            if is_duplicate is not None and is_duplicate(proposal):
                raise InvalidProposalError(
                    "validation", "DuplicateProposal", retryable=True
                )
            return state, proposal, artifact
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
            notify_checkpoint(observer, state)
            failures += 1
            if error.retryable is False or (
                config.generation_retries is not None
                and failures > config.generation_retries
            ):
                raise
            if (
                error.stage == "provider"
                and error.cause_type != "LLM_TRUNCATED"
                and (
                    config.generation_retries is None
                    or error.cause_type == "OLLAMA_DISCONNECTED"
                )
            ):
                sleep(min(failures, 5))


def notify_checkpoint(
    observer: CheckpointObserver[Candidate] | None,
    state: LLaMEASearchState[Candidate],
) -> None:
    """Publish a checkpoint snapshot when an observer is configured."""
    if observer is not None:
        observer(state)
