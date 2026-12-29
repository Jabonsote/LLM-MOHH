"""Iteration loop and (1+1) acceptance transition for LLaMEA."""

from collections import Counter
from dataclasses import replace
from difflib import SequenceMatcher
from hashlib import sha256
from time import sleep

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
    anonymous_rank_spread,
    attach_comparison_context,
    create_feedback,
    validate_feedback_snapshot,
)
from mohh.search.llamea.history_trace import Trace
from mohh.search.llamea.loop_helpers import (
    _accept_or_reject,
    _restore_repair_context,
    _with_prompt_history,
)
from mohh.search.llamea.mechanism_memory import DesignMemory
from mohh.search.llamea.models import LLaMEAConfig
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
    failed attempts. Transient worker failures replay the same proposal.
    Only operator errors trigger repair. A repeated operator
    source raises ``InvalidProposalError`` when ``novelty_threshold`` is set,
    and patience can stop the loop before ``stop_at``.
    """
    from mohh.search.llamea._generator_context_codec import read_contexts

    iteration = state.completed_iterations
    contexts = read_contexts(
        (state.generation_state or {}).get("proposal_contexts", ())
    )
    targeted_families = [
        context.targeting_family
        for context in contexts[:iteration]
        if context.targeting_family is not None
    ]
    prior_usage = Counter(
        c.prior_source for c in contexts[:iteration] if c.prior_source is not None
    )
    memory = DesignMemory(config.operator_memory)
    pending_retry = None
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
        if config.prompt_rank_spread:
            artifact = anonymous_rank_spread(
                artifact, getattr(evaluate, "ranking_snapshot", None)
            )
        if config.operator_memory:
            notes = (state.generation_state or {}).get("proposal_notes", ())
            if isinstance(notes, (list, tuple, Trace)):
                memory.advance(
                    notes, state.accepted, max(0, iteration - config.prompt_history)
                )
                artifact = replace(artifact, mechanisms=memory.entries())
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
                tuple(targeted_families) if config.family_targeting else (),
                config.exploration_decay,
                config.iterations,
                config.prior_every,
                prior_candidates,
                config.operator_policy,
                prior_usage,
                family_targeting=config.family_targeting,
            )
            if strategy_seed is not None
            else None
        )
        if context and context.prompt_source_candidate_id and config.operator_memory:
            sources: tuple[str, ...] = (context.prompt_source_candidate_id,)
            if context.strategy == "combine":
                sources += (context.compared_incumbent_id,)
            related = memory.related(sources)
            if related:
                artifact = replace(
                    artifact,
                    mechanisms=(*artifact.mechanisms, *related)[
                        -config.operator_memory :
                    ],
                )
        if pending_retry is not None:
            proposal, artifact = pending_retry
            pending_retry = None
        else:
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
                is_duplicate=(
                    lambda candidate: (
                        _repeated_source(state, candidate, config.novelty_threshold)
                        if config.novelty_threshold
                        else False
                    )
                ),
            )
        try:
            scores = _score_with_retries(
                state, proposal, fingerprint, evaluate, config.evaluation_retries
            )
        except LLaMEAEvaluationError as error:
            circuit_breaker = error.cause_type == "CircuitBreaker"
            operator_failure = error.cause_type == "SandboxedOperatorError" or (
                error.cause_type == "SandboxTimeout"
                or (
                    error.cause_type == "SandboxUnavailable"
                    and error.retryable is False
                )
                or error.cause_type == "ValueError"
            )
            infrastructure_failure = (
                error.cause_type
                in {
                    "OSError",
                    "TimeoutError",
                    "ConnectionError",
                    "BrokenPipeError",
                    "ConnectionResetError",
                    "ConnectionRefusedError",
                }
                and error.retryable is True
            )
            if not circuit_breaker and (
                config.generation_retries == 0
                or not (operator_failure or infrastructure_failure)
            ):
                raise
            generator = generate_with_context or generate_with_feedback or generate
            owner = getattr(generator, "__self__", generator)
            remember_failure = getattr(owner, "remember_evaluation_failure", None)
            if callable(remember_failure) and not infrastructure_failure:
                remember_failure(proposal)
            state = record_generation_failure(
                state,
                evaluate,
                "evaluation"
                if infrastructure_failure or error.cause_type == "ValueError"
                else "validation",
                error.cause_type,
                generator,
                None,
                False,
                True,
            )
            notify_checkpoint(observer, state)
            if infrastructure_failure and config.generation_retries is None:
                # Stop repeated outages from consuming a stream of LLM calls.
                outages = sum(
                    f.stage == "evaluation" for f in state.current_failures(iteration)
                )
                pending_retry = (proposal, artifact)
                sleep(min(60, 10 * outages))
            # Evaluation failures do not complete an iteration.  Retry the
            # same proposal identity/iteration so checkpoint identities stay
            # aligned with the accepted trace.
            iteration = state.completed_iterations
            continue
        if context is not None and context.prior_source is not None:
            prior_usage[context.prior_source] += 1
        if context is not None and context.targeting_family is not None:
            targeted_families.append(context.targeting_family)
        if config.diversity or config.operator_memory:
            owner = getattr(generate_with_context, "__self__", generate)
            state = record_operator_family(
                state, proposal, getattr(owner, "latest_mechanism", "")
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
        notify_checkpoint(observer, state)
        iteration = state.completed_iterations
    return state


def _repeated_source(
    state: LLaMEASearchState[Candidate], proposal: Candidate, threshold: float
) -> bool:
    """Whether source similarity reaches the configured SequenceMatcher ratio."""
    source = getattr(proposal, "source", None)
    if not isinstance(source, str):
        return False
    source_hash = sha256(source.encode("utf-8")).hexdigest()
    incumbent = getattr(state, "incumbent", None)
    previous_candidates = ((incumbent,) if incumbent is not None else ()) + tuple(
        state.proposals
    )
    for item in previous_candidates:
        previous = getattr(item, "source", None)
        if not isinstance(previous, str):
            continue
        if getattr(item, "source_sha256", None) == source_hash:
            return True
        if SequenceMatcher(None, previous, source).ratio() >= threshold:
            return True
    return False


def _score_with_retries(
    state: LLaMEASearchState[Candidate],
    proposal: Candidate,
    fingerprint: CandidateFingerprint[Candidate],
    evaluate: EvaluateCohort[Candidate],
    retries: int | None,
) -> tuple[float, float]:
    """Keep the candidate and iteration fixed across infrastructure retries."""
    restore = getattr(evaluate, "restore_state", None)
    attempt = 0
    while True:
        try:
            return score_incumbent_and_proposal(
                state.incumbent,
                state.incumbent_id,
                proposal,
                f"llamea:proposal:{state.completed_iterations + 1}",
                fingerprint,
                evaluate,
            )
        except LLaMEAEvaluationError as error:
            if state.evaluator_state is not None and callable(restore):
                try:
                    restore(state.evaluator_state)
                except Exception as rollback_error:
                    raise RuntimeError("Evaluator rollback failed") from rollback_error
            if error.cause_type not in {
                "OSError",
                "TimeoutError",
                "ConnectionError",
                "BrokenPipeError",
                "ConnectionResetError",
                "ConnectionRefusedError",
                "SandboxUnavailable",
                "SandboxTimeout",
            }:
                raise
            if error.retryable is False or error.cause_type == "SandboxTimeout":
                raise
            attempt += 1
            if retries is not None and attempt > retries:
                raise
            recorder = getattr(evaluate, "record_evaluation_retry", None)
            if callable(recorder):
                recorder(error.candidate_ids, attempt, error.cause_type)
            sleep(min(60.0, float(2 ** min(attempt - 1, 6))))
