"""Prompt rendering helpers for LLM-backed LLaMEA proposal generation."""

from collections.abc import Callable, Mapping
from math import ceil

from mohh.search.llamea.feedback import FeedbackArtifact


def compact_prompt(
    prompt: str,
    context_window: int | None,
    parameters: Mapping[str, object] | tuple[tuple[str, object], ...],
) -> str:
    """Drop optional observations first when the prompt plus output may not fit."""
    if context_window is None:
        return prompt
    settings = dict(parameters)
    output_tokens = settings.get("max_tokens", 1024)
    if isinstance(output_tokens, bool) or not isinstance(output_tokens, int):
        output_tokens = 1024
    # A conservative four-character/token estimate avoids requiring a tokenizer.
    budget = max(1024, (context_window - min(output_tokens, 1024) - 256) * 4)
    if len(prompt) <= budget:
        return prompt
    for marker, next_markers in (
        ("ACCEPTED DESIGN MEMORY", ("Answer in exactly this format:",)),
        (
            "Recent attempts (most recent last):",
            ("Last error:", "Ranking feedback", "Reminder:"),
        ),
    ):
        prompt = _remove_prompt_section(prompt, marker, next_markers)
        if len(prompt) <= budget:
            return prompt
    return prompt


def fit_generation_parameters(
    prompt: str,
    context_window: int | None,
    parameters: Mapping[str, object] | tuple[tuple[str, object], ...],
) -> tuple[tuple[str, object], ...]:
    """Reserve context for the prompt and cap only the requested output budget."""
    settings = dict(parameters)
    if context_window is None:
        return tuple(sorted(settings.items()))
    available = context_window - ceil(len(prompt) / 4) - 256
    if available < 512:
        raise ValueError("prompt exceeds the configured LLM context window")
    output_tokens = settings.get("max_tokens")
    if isinstance(output_tokens, int) and not isinstance(output_tokens, bool):
        settings["max_tokens"] = min(output_tokens, available)
    return tuple(sorted(settings.items()))


def _remove_prompt_section(
    prompt: str, marker: str, next_markers: tuple[str, ...]
) -> str:
    start = prompt.find(marker)
    if start < 0:
        return prompt
    end = len(prompt)
    for next_marker in next_markers:
        position = prompt.find(next_marker, start + len(marker))
        if position >= 0:
            end = min(end, position)
    return (prompt[:start].rstrip() + "\n\n" + prompt[end:].lstrip()).strip()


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
