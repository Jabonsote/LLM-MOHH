"""Prompt rendering helpers for LLM-backed LLaMEA proposal generation."""

from collections.abc import Callable

from mohh.search.llamea.feedback import FeedbackArtifact


def render_with_feedback(
    render: Callable[[object | None], str],
    candidate: object | None,
    feedback: FeedbackArtifact,
) -> str:
    prompt = render(candidate)
    sections = [prompt]
    if feedback.history:
        lines = "\n".join(f"- {entry}" for entry in feedback.history)
        sections.append(f"Recent attempts (most recent last):\n{lines}")
    if feedback.last_error:
        sections.append(f"Last error: {feedback.last_error}")
    if feedback.policy == "disabled":
        return "\n\n".join(sections)
    if (
        len(feedback.values) == 2
        and feedback.incumbent_id is not None
        and feedback.proposal_id is not None
    ):
        incumbent_mean = feedback.values[feedback.incumbent_id]
        proposal_mean = feedback.values[feedback.proposal_id]
        delta = float(proposal_mean) - float(incumbent_mean)
        accepted = (
            "unknown" if feedback.accepted is None else str(feedback.accepted).lower()
        )
        if delta > 0:
            direction = "proposal_worse"
        elif delta < 0:
            direction = "proposal_better"
        else:
            direction = "proposal_tied"
        decision = (
            "The previous proposal was accepted and is now the incumbent."
            if feedback.accepted
            else "The incumbent was retained."
            if feedback.accepted is False
            else "The acceptance decision is unavailable."
        )
        sections.append(
            "Ranking feedback (lower is better): scope=previous_evaluated_cohort_only "
            f"incumbent_mean_rank={float(incumbent_mean):.6g} "
            f"proposal_mean_rank={float(proposal_mean):.6g} "
            f"delta={delta:+.6g} direction={direction} accepted={accepted}. "
            "The comparison is only with the previous evaluated cohort, not the "
            "historical archive. " + decision + " Follow the requested strategy."
        )
    sections.append("Reminder: answer in exactly the requested format.")
    return "\n\n".join(sections)


def append_repair_context(prompt: str, feedback: FeedbackArtifact) -> str:
    if feedback.repair_stage is None:
        return prompt
    cause = feedback.repair_cause_type
    return (
        f"{prompt}\n\nThe previous proposal failed {feedback.repair_stage} "
        f"({cause}). Repair it using the same output format. "
        "Use the diagnostic only to repair the code; do not include it in the output."
    )
