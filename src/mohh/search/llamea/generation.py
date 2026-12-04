"""Candidate and feedback generation adapters for LLaMEA search."""

from collections.abc import Callable, Mapping

from mohh.search.llamea.contracts import (
    Candidate,
    FeedbackFactory,
    Generate,
    GenerateWithFeedback,
)
from mohh.search.llamea.feedback import FeedbackArtifact, build_feedback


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


def create_proposal(
    generate: Generate[Candidate],
    generate_with_feedback: GenerateWithFeedback[Candidate] | None,
    incumbent: Candidate,
    iteration: int,
    feedback: FeedbackArtifact,
) -> Candidate:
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
