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
    variation_prompts: str = "baseline",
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
    source = None if context.strategy in ("create", "combine") else incumbent
    prompt = (
        render(source)
        if feedback.policy == "disabled"
        else render_feedback(source, feedback)
    )
    strategy, instruction = _strategy_instruction(
        context, feedback, variation_prompts, second_source, incumbent
    )
    if strategy == "REFINE" and feedback.accepted is False:
        instruction += " The last rejection concerns a separate proposal."
    if feedback.accepted is False and feedback.values:
        instruction += (
            " The previous proposal did not improve the incumbent. Do not repeat "
            "the same inheritance representation from the recent decisions, even "
            "with different parameters."
        )
    if feedback.rejected_decisions:
        instruction += (
            "\nRECENTLY REJECTED DECISIONS — DO NOT REPEAT\n"
            + "\n".join(f"- {item}" for item in feedback.rejected_decisions)
            + "\nChoose a different inheritance or completion rule."
        )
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
        prompt = f"{source_role}:\n{prompt}"
    return append_repair_context(
        append_blocks(
            prefix + prompt,
            memory_note(memory_capacity, feedback.mechanisms),
            "FINAL DESIGN CHECK\n"
            "Make one structural change only. Before returning, verify that "
            "Modification names a real inheritance or completion rule replacement. "
            "A changed parameter, mask size, cut point, shuffle, reversal or seed "
            "is not sufficient."
        ),
        feedback,
    )


def _strategy_instruction(
    context: ProposalStrategyContext,
    feedback: FeedbackArtifact,
    variation_prompts: str,
    second_source: str | None,
    incumbent: object,
) -> tuple[str, str]:
    strategy = context.strategy.upper()
    if strategy == "COMBINE":
        if not second_source:
            raise ValueError("combination requires incumbent code")
        instruction = (
            "DESIGN TASK — COMBINE\n"
            "SOURCE A is the incumbent. SOURCE B is an unranked classical reference. "
            "Integrate complementary decisions into one construction. Explain in "
            "Modification what each contributes and where they interact. Avoid "
            "random switching or executing both independently.\n\n"
            f"SOURCE A — INCUMBENT:\n{second_source}\n\n"
            f"SOURCE B — CLASSICAL REFERENCE:\n{getattr(incumbent, 'source', '')}"
        )
    elif strategy == "CREATE":
        instruction = (
            "DESIGN TASK — CREATE\n"
            "Design a different inheritance or completion rule. Changing only "
            "parameters or names is insufficient. "
            "Consider increasingly similar parents. "
            "Introduce a new representation, assignment selection, completion rule "
            "or other substantive innovation. Explain how both parents contribute. "
            "Name the innovation in Modification."
        )
        if variation_prompts == "simplify_perturb":
            instruction = (
                "DESIGN TASK — RANDOM STRUCTURAL PERTURBATION\n"
                "Explore a substantially different inheritance or completion "
                "decision. Treat this as a conceptual perturbation of crossover "
                "design, not a cosmetic code edit. Preserve valid permutation "
                "offspring and explain the changed structural rule in Modification."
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
            "Improve the incumbent by replacing one decision that may limit "
            "recombination. Preserve its central mechanism and unrelated choices. "
            "In Modification, specify the original decision and its replacement."
        )
        if variation_prompts == "simplify_perturb":
            instruction = (
                "DESIGN TASK — SIMPLIFY INCUMBENT\n"
                "Simplify the incumbent's recombination procedure while preserving "
                "its central inheritance mechanism. Remove unnecessary passes, "
                "state or branching when possible, and make one meaningful design "
                "improvement. Do not make a cosmetic rewrite. State the change "
                "briefly in Modification."
            )
    question = {
        "CREATE": "Which decision has already been explored? Choose a different "
        "structural principle. You may depart entirely from the incumbent.",
        "COMBINE": "How can both sources contribute to one construction?",
        "REFINE_PRIOR": "What useful property of the reference should remain, "
        "and which decision limits it?",
        "REFINE": "What useful property of the incumbent should remain, "
        "and which single decision limits recombination?",
    }[strategy]
    instruction += (
        "\n\nAPPROACH DECISION\n"
        f"{question} Compare your design with recent modifications. Would the same "
        "parents and seed yield meaningfully different offspring? "
        "If not, reconsider the rule. "
        "Make this decision internally before implementing the crossover. "
        "Report only the resulting change in Modification."
    )
    return strategy, instruction
