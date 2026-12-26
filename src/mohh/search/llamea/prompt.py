"""Prompt rendering helpers for LLM-backed LLaMEA proposal generation."""

import os
import re
from collections.abc import Callable, Mapping
from dataclasses import replace
from functools import lru_cache
from math import ceil
from pathlib import Path

from mohh.infrastructure.llm_contract_validation import ParameterValue
from mohh.search.llamea.feedback import FeedbackArtifact
from mohh.search.llamea.prompt_templates import append_blocks

_OVERHEAD = 256
_MIN_COMPLETION = 512


@lru_cache(maxsize=4)
def _counter(path: str) -> Callable[[str], int]:
    if path and Path(path).is_file():
        try:
            from importlib import import_module

            Tokenizer = import_module("tokenizers").Tokenizer

            tokenizer = Tokenizer.from_file(path)
        except (ImportError, OSError, ValueError):
            pass
        else:
            return lambda text: len(
                tokenizer.encode(text, add_special_tokens=False).ids
            )
    # shortcut: approximate plain text for providers without a local tokenizer.
    return lambda text: ceil(len(text.encode()) / 3)


@lru_cache(maxsize=4096)
def _count(path: str, text: str) -> int:
    return _counter(path)(text)


def token_count(text: str) -> int:
    return _count(os.getenv("MOHH_TOKENIZER_JSON", ""), text)


def bounded_prompt(
    render: Callable[[FeedbackArtifact], str],
    feedback: FeedbackArtifact,
    window: int | None,
    parameters: tuple[tuple[str, ParameterValue], ...],
) -> str:
    """Keep required sections intact and add newest observations first."""
    if feedback.truncated:
        retry = max(1, feedback.truncation_retries)
        compactness = (
            "Return the complete correct implementation. Return only the required "
            "headers and complete Python code. Do not omit code."
            if retry == 1
            else "Return the complete implementation with bounded loops and no "
            "prose outside the required headers and Python code. Do not omit code."
        )
        prefix = (
            f"The previous answer reached the token limit on retry {retry}. "
            f"{compactness}\n"
        )
        feedback = replace(
            feedback, history=feedback.history[-2:], mechanisms=feedback.mechanisms[-2:]
        )
        original = render

        def render_retry(item: FeedbackArtifact) -> str:
            return prefix + original(item)

        render = render_retry
    if window is None or feedback.repair_stage:
        return render(feedback)
    settings = dict(parameters)
    requested = settings.get("max_tokens", settings.get("num_predict", 1024))
    reserve = min(requested if isinstance(requested, int) else 1024, window // 2)
    budget = window - reserve - _OVERHEAD
    full = render(feedback)
    if token_count(full) <= budget:
        return full
    required = render(replace(feedback, history=(), mechanisms=()))
    remaining = budget - token_count(required)
    history: list[str] = []
    designs: list[str] = []
    # Reserve separators and headings, then verify the composed token count.
    for entries, selected in (
        (feedback.history, history),
        (feedback.mechanisms, designs),
    ):
        for entry in reversed(entries):
            cost = token_count(entry) + (32 if not selected else 3)
            if cost <= remaining:
                remaining -= cost
                selected.append(entry)
            else:
                # Keep a contiguous suffix so an older probe cannot become current.
                break
    while history or designs:
        trial = replace(
            feedback,
            history=tuple(reversed(history)),
            mechanisms=tuple(reversed(designs)),
        )
        candidate = render(trial)
        if token_count(candidate) <= budget:
            return candidate
        (designs or history).pop()
    return required


def fit_generation_parameters(
    prompt: str,
    context_window: int | None,
    parameters: Mapping[str, ParameterValue] | tuple[tuple[str, ParameterValue], ...],
) -> tuple[tuple[str, ParameterValue], ...]:
    """Reserve context for the prompt and cap only the requested output budget."""
    settings = dict(parameters)
    if context_window is None:
        return tuple(sorted(settings.items()))
    available = context_window - token_count(prompt) - _OVERHEAD
    if available < _MIN_COMPLETION:
        raise ValueError("prompt exceeds the configured LLM context window")
    output_key = (
        "max_tokens"
        if "max_tokens" in settings
        else "num_predict"
        if "num_predict" in settings
        else None
    )
    output_tokens = settings.get(output_key) if output_key else None
    if isinstance(output_tokens, int) and not isinstance(output_tokens, bool):
        settings[output_key] = min(output_tokens, available)
    return tuple(sorted(settings.items()))


def render_with_feedback(  # noqa: C901 - renders the bounded prompt sections
    render: Callable[[object | None], str],
    candidate: object | None,
    feedback: FeedbackArtifact,
) -> str:
    prompt = render(candidate)
    sections = [prompt]
    if feedback.incumbent_change:
        sections.append(feedback.incumbent_change)
    if feedback.rejected_decisions:
        sections.append(
            "RECENT STRUCTURAL DECISIONS\n"
            "The following changes were already rejected:\n"
            + "\n".join(f"- {item}" for item in feedback.rejected_decisions)
            + "\nChanging subset size, sampling bounds, cut count or fixed "
            "proportions alone is not a new construction decision. Do not reuse "
            "the same representation named above under a new label. Choose a "
            "different inheritance or completion decision, and state it as "
            "replace <old decision> with <new decision> in Modification."
        )
        repetition = _repetition_constraint(feedback.rejected_decisions)
        if repetition:
            sections.append(repetition)
        if len(feedback.rejected_decisions) >= 3:
            sections.append(
                "REJECTION STREAK\n"
                "At least three recent proposals were rejected. Do not rename or "
                "slightly parameterize any of those construction decisions. Choose "
                "one inheritance or completion rule not present in the list, and "
                "make Modification state the exact old rule and its replacement."
            )
    if feedback.competitive_change:
        sections.append(
            "PREVIOUS COMPETITIVE MODIFICATION\n"
            f"Modification: {feedback.competitive_change}\n"
            "This proposal tied the incumbent. Reuse its useful property only "
            "as part of a different construction decision."
        )
    if feedback.history:
        lines = "\n".join(f"- {entry}" for entry in feedback.history)
        sections.append(f"Recent attempts (most recent last):\n{lines}")
    if feedback.last_error:
        sections.append(f"Last error: {feedback.last_error}")
    behavior_constraint = _behavior_constraint(feedback.history)
    if behavior_constraint:
        sections.append(behavior_constraint)
    if feedback.policy == "disabled":
        return append_blocks(*sections)
    if (
        len(feedback.values) == 2
        and feedback.incumbent_id is not None
        and feedback.proposal_id is not None
    ):
        incumbent_mean = feedback.values[feedback.incumbent_id]
        proposal_mean = feedback.values[feedback.proposal_id]
        delta = float(proposal_mean) - float(incumbent_mean)
        direction = (
            "proposal_better" if delta < 0 else "proposal_worse" if delta > 0 else "tie"
        )
        accepted = (
            "unknown" if feedback.accepted is None else str(feedback.accepted).lower()
        )
        decision = (
            "The previous proposal is now the incumbent."
            if feedback.accepted is True
            else "The incumbent remains unchanged."
            if feedback.accepted is False
            else "The acceptance decision is unavailable."
        )
        sections.append(
            "Ranking feedback (lower is better): scope=previous_evaluated_cohort_only "
            f"incumbent_mean_rank={float(incumbent_mean):.6g} "
            f"proposal_mean_rank={float(proposal_mean):.6g} "
            f"delta={delta:+.6g} direction={direction} accepted={accepted}. "
            "Delta = proposal minus incumbent. Ranks are local to each comparison. "
            f"Decision: {decision}"
        )
        if feedback.accepted is False and delta == 0:
            sections.append(
                "The proposal tied the incumbent in this comparison. Superiority "
                "was not established. Consider combining a useful property of "
                "the proposal with a different construction decision. The next "
                "Modification must name the structural decision being replaced."
            )
        elif feedback.accepted is False and delta > 0:
            sections.append(
                "ACTIONABLE RANKING CONSTRAINT\n"
                "The proposal was worse. Do not preserve its central inheritance "
                "decision under a new name or with a different random mask.\n"
                "Your next proposal must identify one concrete structural decision "
                "that changes because of this result. State it as replace <old "
                "decision> with <new decision> in Modification."
            )
        sections.append(
            "NEXT STRUCTURAL DECISION\n"
            "Before writing code, choose one central inheritance or completion "
            "decision to replace. The next proposal must implement that change "
            "and state it as replace <old decision> with <new decision> in "
            "Modification. Changing only subset size, sampling bounds, cut "
            "points, mask density, fixed proportions, shuffle, reversal or "
            "random seed does not count as a structural change. Do not copy the "
            "current incumbent's central representation unchanged; preserve only "
            "a useful property and replace the construction rule itself."
        )

    return append_blocks(*sections)


def _behavior_constraint(history: tuple[str, ...]) -> str:
    """Turn recent parent-sensitivity observations into bounded actions."""
    entries = [entry for entry in history[-3:] if "; behavior=" in entry]
    if not entries:
        return ""
    observations = []
    constraints = []
    for entry in entries:
        observation = entry.rpartition("; behavior=")[2].partition("; modification=")[0]
        if observation and observation not in observations:
            observations.append(observation)
        for parent, child in re.findall(
            r"Changing parent ([AB]) had no effect on child ([12])", observation
        ):
            constraints.append(
                f"make parent {parent} affect child {child} through inheritance, "
                "completion, mapping or another explicit construction step"
            )
        for child, parent in re.findall(
            r"Child ([12]) inherited no distinct ([AB]) assignments", observation
        ):
            constraints.append(
                f"explain how parent {parent} influences child {child} through order, "
                "mapping or completion, or revise the rule if it has no influence. "
                "Direct copying is optional"
            )
        if (
            "Synthetic outputs match" in observation
            or "Probe match with" in observation
        ):
            constraints.append(
                "identify which construction decision caused the similarity and "
                "replace that decision in the next proposal"
            )
    constraints = list(dict.fromkeys(constraints))
    if not constraints:
        return ""
    return (
        "RECENT BEHAVIORAL EVIDENCE\n"
        + "\n".join(f"- {item}" for item in observations)
        + "\nThe next proposal must address at least one of these observations "
        "through a changed inheritance or completion rule.\n"
        + "; ".join(constraints)
        + ". Explain this correction in Modification."
    )


def _repetition_constraint(decisions: tuple[str, ...]) -> str:
    """Turn repeated subset/segment completion into one concrete constraint."""
    recent = decisions[-3:]
    markers = ("position", "segment", "order crossover", "remaining", "subset")
    repeated = sum(
        any(marker in decision.lower() for marker in markers) for decision in recent
    )
    if repeated < 2:
        return ""
    return (
        "REPEATED CONSTRUCTION PATTERN — HARD CONSTRAINT\n"
        "Recent rejected proposals repeatedly select positions or segments and "
        "fill the remaining slots from the other parent. Do not propose another "
        "variant with a new order, rotation or shuffle. A position/segment subset "
        "followed by complement filling is invalid for the next proposal. Replace "
        "that inheritance rule with a different mapping, cycle, adjacency or other "
        "non-complement construction, and name the replacement in Modification."
    )


def append_repair_context(prompt: str, feedback: FeedbackArtifact) -> str:
    if feedback.repair_stage is None:
        return prompt
    cause = feedback.repair_cause_type
    return append_blocks(
        prompt,
        f"The previous proposal failed {feedback.repair_stage} "
        f"({cause}). Repair it using the same output format. "
        "Use the diagnostic only to repair the code; do not include it in the output. "
        "Return only the four required headers and the complete Python implementation.",
    )


def fit_repair(prompt: str, data: str, window: int | None) -> str:
    """Budget the actual formatted request, reserving room for generation."""
    full = append_blocks(prompt, data)
    if window is None or token_count(full) <= window - _OVERHEAD - _MIN_COMPLETION:
        return full
    low, high = 0, len(data)
    best = prompt
    while low + 1 < high:
        mid = (low + high) // 2
        trial = append_blocks(prompt, data[:mid] + "\n[truncated]")
        if token_count(trial) <= window - _OVERHEAD - _MIN_COMPLETION:
            low, best = mid, trial
        else:
            high = mid
    return best
