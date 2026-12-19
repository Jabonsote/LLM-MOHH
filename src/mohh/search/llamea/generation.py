"""Candidate and feedback generation adapters for LLaMEA search."""

from collections.abc import Callable, Mapping
from dataclasses import replace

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


def attach_comparison_context(
    feedback: FeedbackArtifact,
    incumbent_id: str,
    snapshot: RankingSnapshot | None,
    accepted: bool | None,
) -> FeedbackArtifact:
    """Attach explicit cohort roles instead of relying on mapping order."""
    if feedback.policy != "ranking" or snapshot is None:
        return feedback
    if len(snapshot.candidate_ids) != 2 or incumbent_id not in snapshot.candidate_ids:
        raise ValueError("LLaMEA ranking feedback requires a two-candidate cohort")
    other_id = next(
        candidate for candidate in snapshot.candidate_ids if candidate != incumbent_id
    )
    # ``incumbent_id`` is the post-transition state.  When the proposal was
    # accepted, the previous incumbent is the other member of the snapshot.
    evaluated_incumbent_id, evaluated_proposal_id = (
        (other_id, incumbent_id) if accepted else (incumbent_id, other_id)
    )
    differences = [
        ranks[evaluated_proposal_id] - ranks[evaluated_incumbent_id]
        for ranks in snapshot.instance_ranks.values()
    ]
    outcomes = None
    if differences:
        wins = sum(d < 0 for d in differences)
        ties = differences.count(0)
        outcomes = (wins, ties, len(differences) - wins - ties)
    return replace(
        feedback,
        outcomes=outcomes,
        incumbent_id=evaluated_incumbent_id,
        proposal_id=evaluated_proposal_id,
        accepted=accepted,
    )


def validate_feedback_snapshot(  # noqa: C901 - validates one complete snapshot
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
        value is not None
        for value in (feedback.incumbent_id, feedback.proposal_id, feedback.accepted)
    ):
        if (
            feedback.incumbent_id is None
            or feedback.proposal_id is None
            or set((feedback.incumbent_id, feedback.proposal_id))
            != set(snapshot.candidate_ids)
        ):
            raise ValueError("ranking feedback roles differ from the active snapshot")
    if any(
        candidate not in snapshot.fitness or score != snapshot.fitness[candidate]
        for candidate, score in feedback.values.items()
    ):
        raise ValueError("ranking feedback values differ from the active snapshot")
    if feedback.accepted is not None:
        if feedback.proposal_id is None or feedback.incumbent_id is None:
            raise ValueError("ranking feedback acceptance requires both identities")
        delta = (
            snapshot.fitness[feedback.proposal_id]
            - snapshot.fitness[feedback.incumbent_id]
        )
        if (feedback.accepted and delta > 0) or (
            feedback.accepted is False and delta < 0
        ):
            raise ValueError("ranking feedback acceptance disagrees with mean ranks")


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
