"""Prompt assembly for LLaMEA proposal generation."""

from collections.abc import Callable

from mohh.search.llamea.feedback import FeedbackArtifact
from mohh.search.llamea.prompt import append_repair_context
from mohh.search.llamea.strategy import ProposalStrategyContext


def feedback_prompt(
    render: Callable[[object | None], str],
    render_feedback: Callable[[object | None, FeedbackArtifact], str],
    incumbent: object,
    feedback: FeedbackArtifact,
    memory_capacity: int = 0,
) -> str:
    """Render a prompt with feedback policy and repair context."""
    from mohh.search.llamea.mechanism_memory import memory_note

    prompt = (
        render(incumbent)
        if feedback.policy == "disabled"
        else render_feedback(incumbent, feedback)
    )
    return append_repair_context(
        prompt + memory_note(memory_capacity, feedback.mechanisms), feedback
    )


def strategy_prompt(
    render: Callable[[object | None], str],
    render_feedback: Callable[[object | None, FeedbackArtifact], str],
    incumbent: object,
    iteration: int,
    feedback: FeedbackArtifact,
    context: ProposalStrategyContext,
    memory_capacity: int = 0,
) -> str:
    """Render a strategy-labelled prompt while validating context iteration."""
    from mohh.search.llamea.mechanism_memory import memory_note

    if context.iteration != iteration:
        raise ValueError("proposal context iteration does not match generator call")
    source = incumbent if context.strategy == "refine" else None
    prompt = (
        render(source)
        if feedback.policy == "disabled"
        else render_feedback(source, feedback)
    )
    prefix = f"Proposal strategy: {context.strategy.upper()}.\n"
    if context.prior_source is not None:
        prefix += (
            f"Refinement source: {context.prompt_source_candidate_id} (prior). "
            "Previous scores describe the evaluated pair, not this source.\n"
        )
    if context.targeting_family:
        prefix += (
            f"Target mechanism family: {context.targeting_family} "
            "(least explored so far).\n"
        )
    return append_repair_context(
        prefix + prompt + memory_note(memory_capacity, feedback.mechanisms), feedback
    )
