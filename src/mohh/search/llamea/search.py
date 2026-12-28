"""Provider-independent (1+1) LLaMEA search orchestration."""

from collections.abc import Callable
from dataclasses import replace

from mohh.search.llamea._proposal_attempts import notify_checkpoint
from mohh.search.llamea.contracts import (
    Candidate,
    CandidateFingerprint,
    EvaluateCohort,
    FeedbackFactory,
    Generate,
    GenerateWithContext,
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
    generate_with_context: GenerateWithContext[Candidate] | None = None,
    strategy_seed: int | None = None,
    feedback_factory: FeedbackFactory[Candidate] | None = None,
    resume_state: LLaMEASearchState[Candidate] | None = None,
    max_new_iterations: int | None = None,
    checkpoint_observer: CheckpointObserver[Candidate] | None = None,
    prior_candidates: tuple[tuple[str, str], ...] = (),
) -> LLaMEAResult[Candidate]:
    """Run or resume search only at complete iteration boundaries.

    Starts from ``initial`` or from ``resume_state``, runs at most
    ``max_new_iterations`` iterations (all remaining ones by default) and
    never exceeds ``config.iterations`` overall. Resuming requires the same
    proposal strategy seed as the checkpoint. ``checkpoint_observer`` is
    notified at the initial boundary and after every completed iteration, so
    it can persist resumable state.

    Raises ``ValueError`` for an invalid run limit, a feedback factory without
    a feedback-aware generator, a strategy seed not paired with a contextual
    generator, or a checkpoint whose strategy seed differs.
    """
    validate_run_limit(max_new_iterations)
    if feedback_factory is not None and generate_with_feedback is None:
        raise ValueError("feedback factory requires a feedback-aware generator")
    if (generate_with_context is None) != (strategy_seed is None):
        raise ValueError(
            "proposal strategy seed and contextual generator are required together"
        )
    if strategy_seed is not None and (
        type(strategy_seed) is not int or strategy_seed < 0
    ):
        raise ValueError("proposal strategy seed must be non-negative")
    generator_callback = generate_with_context or generate_with_feedback or generate
    if (
        resume_state is not None
        and resume_state.proposal_strategy_seed != strategy_seed
    ):
        raise ValueError("LLaMEA checkpoint proposal strategy seed does not match")
    state = _start_state(
        initial,
        config,
        candidate_fingerprint,
        evaluate_cohort,
        generator_callback,
        resume_state,
        strategy_seed,
    )
    last_accepted = max(
        (index for index, accepted in enumerate(state.accepted, 1) if accepted),
        default=0,
    )
    state = replace(
        state,
        best_score=state.scores[last_accepted],
        best_iteration=last_accepted,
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
        strategy_seed,
        generate_with_context,
        prior_candidates,
    )
    return LLaMEAResult.from_state(state, config.iterations)


def _start_state(
    initial: Candidate,
    config: LLaMEAConfig,
    fingerprint: CandidateFingerprint[Candidate],
    evaluate: EvaluateCohort[Candidate],
    generator_callback: Callable[..., object],
    resume: LLaMEASearchState[Candidate] | None,
    strategy_seed: int | None,
) -> LLaMEASearchState[Candidate]:
    if resume is None:
        return initial_state(
            initial,
            config,
            fingerprint,
            evaluate,
            generator_callback,
            strategy_seed,
        )
    return restore_state(
        initial, config, fingerprint, evaluate, resume, generator_callback
    )


def validate_run_limit(max_new_iterations: int | None) -> None:
    """Reject a run limit that is not a positive integer, if one is given."""
    if max_new_iterations is not None and (
        type(max_new_iterations) is not int or max_new_iterations < 1
    ):
        raise ValueError("maximum new iterations must be a positive integer")
