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
) -> str:
    """Render a prompt with feedback policy and repair context."""
    prompt = (
        render(incumbent)
        if feedback.policy == "disabled"
        else render_feedback(incumbent, feedback)
    )
    return append_repair_context(prompt, feedback)


def strategy_prompt(
    render: Callable[[object | None], str],
    render_feedback: Callable[[object | None, FeedbackArtifact], str],
    incumbent: object,
    iteration: int,
    feedback: FeedbackArtifact,
    context: ProposalStrategyContext,
) -> str:
    """Render a strategy-labelled prompt while validating context iteration."""
    if context.iteration != iteration:
        raise ValueError("proposal context iteration does not match generator call")
    source = incumbent if context.strategy == "refine" else None
    prompt = (
        render(source)
        if feedback.policy == "disabled"
        else render_feedback(source, feedback)
    )
    prefix = f"Proposal strategy: {context.strategy.upper()}.\n"
    return append_repair_context(prefix + prompt, feedback)
