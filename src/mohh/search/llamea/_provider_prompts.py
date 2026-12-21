"""Prompt assembly for LLaMEA proposal generation."""

from collections.abc import Callable

from mohh.search.llamea.feedback import FeedbackArtifact
from mohh.search.llamea.prompt import append_repair_context
from mohh.search.llamea.prompt_templates import append_blocks, render_repair_template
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
        render_repair_template()
        if feedback.repair_stage
        else render(incumbent)
        if feedback.policy == "disabled"
        else render_feedback(incumbent, feedback)
    )
    return append_repair_context(
        append_blocks(
            prompt,
            (
                ""
                if feedback.repair_stage
                else memory_note(memory_capacity, feedback.mechanisms)
            ),
        ),
        feedback,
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
            "DESIGN TASK — REPAIR\n"
            "Preserve the intended mechanism where possible. "
            "Correct the supplied "
            "defect and return the complete implementation.\n\n"
            + render_repair_template(),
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
            "DESIGN TASK — COMBINE\n"
            "SOURCE A is the current accepted incumbent. SOURCE B "
            "is a classical "
            "reference operator without ranking information. "
            "Integrate complementary "
            "decisions into one coherent procedure. Do not choose "
            "randomly between "
            "the sources or execute both independently. In "
            "Modification, state each source's contribution.\n"
            f"INCUMBENT OPERATOR SOURCE (SOURCE A):\n{second_source}"
        )
    elif strategy == "CREATE":
        instruction = (
            "DESIGN TASK — CREATE\n"
            "Develop a recombination rule that explores a "
            "structural principle "
            "different from recent attempts. Explain how both parents "
            "contribute. In Modification, name the new structural "
            "principle. Avoid cosmetic changes and known "
            "operator copies without a meaningful algorithmic change."
        )
    elif context.prior_source is not None:
        strategy = "REFINE_PRIOR"
        instruction = (
            "DESIGN TASK — REFINE A REFERENCE OPERATOR\n"
            "The supplied source is a classical reference "
            "operator. It has no "
            "ranking result in the current comparison. Develop a "
            "meaningful variant "
            "of its inheritance or completion rule and state which "
            "decision replaces the original."
        )
    else:
        instruction = (
            "DESIGN TASK — REFINE\n"
            "The supplied source is the current accepted "
            "incumbent. Preserve its "
            "central inheritance mechanism and change one "
            "meaningful decision. "
            "Keep unrelated choices stable and specify the old decision "
            "and its replacement."
        )
    if strategy == "REFINE" and feedback.accepted is False:
        instruction += " The last rejection concerns a separate proposal."
    prefix = f"{instruction}\n"
    if context.targeting_family:
        prefix += (
            f"Target mechanism family: {context.targeting_family} "
            "(least requested among prior CREATE attempts).\n"
        )
    source_role = (
        "REFERENCE OPERATOR SOURCE"
        if context.prior_source is not None
        else "INCUMBENT OPERATOR SOURCE"
    )
    if source is not None:
        prompt = _label_source(prompt, source_role)
    return append_repair_context(
        append_blocks(
            prefix + prompt, memory_note(memory_capacity, feedback.mechanisms)
        ),
        feedback,
    )


def _label_source(prompt: str, role: str) -> str:
    body, marker, source = prompt.partition("Operator source:\n")
    if marker:
        return f"{body}{role}:\n{source}"
    return f"{role}:\n{prompt}"
