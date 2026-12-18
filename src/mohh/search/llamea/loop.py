"""Iteration loop and (1+1) acceptance transition for LLaMEA."""

from mohh.search.llamea._proposal_attempts import (
    CheckpointObserver,
    ensure_retry_budget,
    generate_proposal_with_retries,
    notify_checkpoint,
)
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
from mohh.search.llamea.diversity import record_operator_family
from mohh.search.llamea.errors import LLaMEAEvaluationError
from mohh.search.llamea.generation import (
    attach_comparison_context,
    create_feedback,
    validate_feedback_snapshot,
)
from mohh.search.llamea.loop_helpers import (
    _accept_or_reject,
    _restore_repair_context,
    _with_prompt_history,
)
from mohh.search.llamea.models import LLaMEAConfig
from mohh.search.llamea.resume import evaluator_snapshot
from mohh.search.llamea.state import LLaMEASearchState
from mohh.search.llamea.strategy import build_proposal_context
from mohh.search.llamea.transitions import record_generation_failure


def run_iterations(  # noqa: C901 - one loop owns the search state transitions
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
    prior_candidates: tuple[tuple[str, str], ...] = (),
) -> LLaMEASearchState[Candidate]:
    """Run the (1+1) acceptance loop from the state up to ``stop_at``.

    Each iteration builds a feedback artifact, optionally derives a proposal
    strategy context, generates one proposal with bounded retries, scores it
    against the incumbent in a single cohort and accepts it only when strictly
    better (or equal with ``accept_equal``). The returned state is the last
    completed boundary, so iteration is resumable and deterministic given the
    same generators, evaluator, ``strategy_seed`` and ``config``.

    ``observer`` receives every durable boundary, including ones produced by
    failed attempts. Evaluation failures are converted into recorded
    generation failures and retried only while ``generation_retries`` allows
    it; otherwise ``LLaMEAEvaluationError`` propagates. A repeated operator
    source raises ``InvalidProposalError`` when ``novelty_threshold`` is set,
    and patience can stop the loop before ``stop_at``.
    """
    from mohh.search.llamea.mechanism_memory import remember, reset

    if config.operator_memory:
        reset(config.operator_memory)
        for family in state.operator_families[-config.operator_memory :]:
            remember(config.operator_memory, family)
    iteration = state.completed_iterations
    while iteration < stop_at:
        if config.patience and iteration - state.best_iteration >= config.patience:
            break
        ensure_retry_budget(state, iteration, config)
        artifact = create_feedback(
            feedback_factory,
            state.incumbent,
            state.incumbent_score,
            iteration,
            comparison_available=state.completed_iterations > 0,
        )
        artifact = attach_comparison_context(
            artifact,
            state.incumbent_id,
            getattr(evaluate, "ranking_snapshot", None),
            state.accepted[-1] if state.accepted else None,
        )
        artifact = _restore_repair_context(artifact, state, iteration)
        artifact = _with_prompt_history(artifact, state, config)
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
                state.operator_families if config.diversity else (),
                config.exploration_decay,
                stop_at,
                config.prior_every,
                prior_candidates,
                config.operator_policy,
            )
            if strategy_seed is not None
            else None
        )
        state, proposal, artifact = generate_proposal_with_retries(
            state,
            evaluate,
            iteration,
            artifact,
            config,
            generate,
            generate_with_feedback,
            generate_with_context,
            context,
            observer,
        )
        if config.novelty_threshold and _repeated_source(state, proposal):
            from mohh.search.llamea.errors import InvalidProposalError

            raise InvalidProposalError(
                "validation", "DuplicateProposal", retryable=True
            )
        evaluator_before = evaluator_snapshot(evaluate)
        try:
            scores = score_incumbent_and_proposal(
                state.incumbent,
                state.incumbent_id,
                proposal,
                f"llamea:proposal:{iteration + 1}",
                fingerprint,
                evaluate,
            )
        except LLaMEAEvaluationError as error:
            restore = getattr(evaluate, "restore_state", None)
            if evaluator_before is not None and callable(restore):
                try:
                    restore(evaluator_before)
                except Exception as rollback_error:
                    error.add_note(
                        "LLaMEA evaluator rollback failed: "
                        f"{type(rollback_error).__name__}: {rollback_error}"
                    )
                    raise
            if config.generation_retries < 1:
                raise
            state = record_generation_failure(
                state,
                evaluate,
                "validation",
                "EvaluationError",
                generate_with_context or generate_with_feedback or generate,
                None,
                False,
                True,
            )
            notify_checkpoint(observer, state)
            # Evaluation failures do not complete an iteration.  Retry the
            # same proposal identity/iteration so checkpoint identities stay
            # aligned with the accepted trace.
            iteration = state.completed_iterations
            continue
        if config.diversity or config.operator_memory:
            state = record_operator_family(state, proposal)
        if config.operator_memory:
            from mohh.search.llamea.mechanism_memory import remember

            remember(config.operator_memory, state.operator_families[-1])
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
        notify_checkpoint(observer, state)
        iteration = state.completed_iterations
    return state


def _repeated_source(state: LLaMEASearchState[Candidate], proposal: Candidate) -> bool:
    """Whether the proposal repeats an already generated operator source."""
    source = getattr(proposal, "source", None)
    if not isinstance(source, str):
        return False
    return any(getattr(item, "source", None) == source for item in state.proposals)
