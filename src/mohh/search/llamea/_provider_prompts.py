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
    second_source: str | None = None,
) -> str:
    """Render a strategy-labelled prompt while validating context iteration."""
    from mohh.search.llamea.mechanism_memory import memory_note

    if context.iteration != iteration:
        raise ValueError("proposal context iteration does not match generator call")
    if feedback.repair_stage:
        return append_repair_context(
            "Proposal strategy: REPAIR. Preserve the failed mechanism.\n"
            + render(None).replace("Generate a new implementation from scratch.", ""),
            feedback,
        )
    source = None if context.strategy == "create" else incumbent
    prompt = (
        render(source)
        if feedback.policy == "disabled"
        else render_feedback(source, feedback)
    )
    strategy = context.strategy.upper()
    if strategy == "COMBINE":
        if not second_source:
            raise ValueError("combination requires incumbent code")
        instruction = (
            "Integrate complementary mechanisms from the prior and incumbent "
            "into one procedure. Do not switch randomly between implementations.\n"
            f"Incumbent source:\n{second_source}\nThe other source is a prior."
        )
    elif strategy == "CREATE":
        instruction = "Invent a distinct structural rule, not a cosmetic variation."
    else:
        if context.prior_source is not None:
            strategy = "REFINE_PRIOR"
        instruction = (
            "Change one meaningful inheritance decision in the supplied source. "
            "Preserve useful properties and describe the change."
        )
    prefix = f"Proposal strategy: {strategy}.\n{instruction}\n"
    if context.prior_source is not None:
        prefix += "Previous ranks describe the evaluated pair, not the prior.\n"
    if context.targeting_family:
        prefix += (
            f"Target mechanism family: {context.targeting_family} "
            "(least explored so far).\n"
        )
    return append_repair_context(
        prefix + prompt + memory_note(memory_capacity, feedback.mechanisms), feedback
    )
