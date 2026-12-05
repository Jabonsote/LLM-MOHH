"""Provider-independent (1+1) LLaMEA search orchestration."""

from collections.abc import Callable

from mohh.search.llamea.contracts import (
    Candidate,
    CandidateFingerprint,
    EvaluateCohort,
    FeedbackFactory,
    Generate,
    GenerateWithFeedback,
)
from mohh.search.llamea.generation import (
    resolve_feedback_factory,
)
from mohh.search.llamea.loop import run_iterations
from mohh.search.llamea.models import LLaMEAConfig, LLaMEAResult
from mohh.search.llamea.resume import restore_state
from mohh.search.llamea.state import LLaMEASearchState
from mohh.search.llamea.transitions import initial_state

CheckpointObserver = Callable[[LLaMEASearchState[Candidate]], None]


def run_llamea(
    initial: Candidate,
    config: LLaMEAConfig,
    *,
    generate: Generate[Candidate],
    evaluate_cohort: EvaluateCohort[Candidate],
    candidate_fingerprint: CandidateFingerprint[Candidate],
    generate_with_feedback: GenerateWithFeedback[Candidate] | None = None,
    feedback_factory: FeedbackFactory[Candidate] | None = None,
    resume_state: LLaMEASearchState[Candidate] | None = None,
    max_new_iterations: int | None = None,
    checkpoint_observer: CheckpointObserver[Candidate] | None = None,
) -> LLaMEAResult[Candidate]:
    """Run or resume search only at complete iteration boundaries."""
    validate_run_limit(max_new_iterations)
    if feedback_factory is not None and generate_with_feedback is None:
        raise ValueError("feedback factory requires a feedback-aware generator")
    generator_callback = generate_with_feedback or generate
    state = _start_state(
        initial,
        config,
        candidate_fingerprint,
        evaluate_cohort,
        generator_callback,
        resume_state,
    )
    notify_checkpoint(checkpoint_observer, state)
    stop_at = min(
        config.iterations,
        state.completed_iterations + (max_new_iterations or config.iterations),
    )
    state = run_iterations(
        state,
        stop_at,
        config,
        candidate_fingerprint,
        evaluate_cohort,
        generate,
        generate_with_feedback,
        resolve_feedback_factory(generate_with_feedback, feedback_factory),
        checkpoint_observer,
    )
    return LLaMEAResult.from_state(state, config.iterations)


def _start_state(
    initial: Candidate,
    config: LLaMEAConfig,
    fingerprint: CandidateFingerprint[Candidate],
    evaluate: EvaluateCohort[Candidate],
    generator_callback: Callable[..., object],
    resume: LLaMEASearchState[Candidate] | None,
) -> LLaMEASearchState[Candidate]:
    if resume is None:
        return initial_state(initial, config, fingerprint, evaluate, generator_callback)
    return restore_state(
        initial, config, fingerprint, evaluate, resume, generator_callback
    )


def notify_checkpoint(
    observer: CheckpointObserver[Candidate] | None,
    state: LLaMEASearchState[Candidate],
) -> None:
    if observer is not None:
        observer(state)


def validate_run_limit(max_new_iterations: int | None) -> None:
    if max_new_iterations is not None and (
        type(max_new_iterations) is not int or max_new_iterations < 1
    ):
        raise ValueError("maximum new iterations must be a positive integer")
