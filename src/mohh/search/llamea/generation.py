"""Candidate and feedback generation adapters for LLaMEA search."""

from collections.abc import Callable, Mapping

from mohh.ranking import RankingSnapshot
from mohh.search.llamea.contracts import (
    Candidate,
    FeedbackFactory,
    Generate,
    GenerateWithContext,
    GenerateWithFeedback,
)
from mohh.search.llamea.feedback import FeedbackArtifact, build_feedback
from mohh.search.llamea.strategy import ProposalStrategyContext


def resolve_feedback_factory(
    generator: GenerateWithFeedback[Candidate] | None,
    factory: FeedbackFactory[Candidate] | None,
) -> FeedbackFactory[Candidate] | None:
    if generator is None or factory is not None:
        return factory
    return lambda _candidate, _score, _iteration: build_feedback("disabled")


def create_feedback(
    factory: FeedbackFactory[Candidate] | None,
    candidate: Candidate,
    score: float,
    iteration: int,
    comparison_available: bool = True,
) -> FeedbackArtifact:
    if not comparison_available:
        return build_feedback("disabled", reason="no_comparable_cohort")
    if factory is None:
        return build_feedback("disabled")
    feedback = factory(candidate, score, iteration)
    if not isinstance(feedback, FeedbackArtifact):
        raise ValueError("feedback factory must return a FeedbackArtifact")
    return feedback


def validate_feedback_snapshot(
    feedback: FeedbackArtifact,
    snapshot: RankingSnapshot | None,
    candidate_id: str,
) -> None:
    """Reject ranking feedback detached from the evaluator's active snapshot."""
    if feedback.policy != "ranking":
        return
    if snapshot is None:
        raise ValueError("ranking feedback requires an active snapshot")
    if feedback.context_id != snapshot.snapshot_id:
        raise ValueError("ranking feedback does not match the active snapshot")
    if candidate_id not in snapshot.candidate_ids:
        raise ValueError("feedback candidate is absent from the active snapshot")
    if candidate_id not in feedback.values:
        raise ValueError("ranking feedback omits the incumbent score")
    if any(
        candidate not in snapshot.fitness or score != snapshot.fitness[candidate]
        for candidate, score in feedback.values.items()
    ):
        raise ValueError("ranking feedback values differ from the active snapshot")


def create_proposal(
    generate: Generate[Candidate],
    generate_with_feedback: GenerateWithFeedback[Candidate] | None,
    generate_with_context: GenerateWithContext[Candidate] | None,
    incumbent: Candidate,
    iteration: int,
    feedback: FeedbackArtifact,
    context: ProposalStrategyContext | None,
) -> Candidate:
    if generate_with_context is not None:
        if context is None:
            raise ValueError("contextual proposal generation requires strategy context")
        return generate_with_context(incumbent, iteration, feedback, context)
    if context is not None:
        raise ValueError("strategy context requires a contextual generator")
    if generate_with_feedback is not None:
        return generate_with_feedback(incumbent, iteration, feedback)
    return generate(incumbent, iteration)


def snapshot_generator(callback: Callable[..., object]) -> dict[str, object] | None:
    owner = _callback_owner(callback)
    snapshot = getattr(owner, "snapshot_state", None)
    if not callable(snapshot):
        return None
    state = snapshot()
    if not isinstance(state, Mapping) or any(not isinstance(key, str) for key in state):
        raise ValueError("generator checkpoint must be a string-keyed object")
    return dict(state)


def restore_generator(
    callback: Callable[..., object], state: Mapping[str, object] | None
) -> None:
    owner = _callback_owner(callback)
    restore = getattr(owner, "restore_state", None)
    snapshot = getattr(owner, "snapshot_state", None)
    if state is not None:
        if not callable(restore):
            raise ValueError("generator cannot restore checkpoint state")
        restore(state)
    elif callable(snapshot):
        raise ValueError("checkpoint is missing the stateful generator snapshot")


def _callback_owner(callback: Callable[..., object]) -> object:
    return getattr(callback, "__self__", callback)
