"""Acceptance transition and repair-context helpers for the LLaMEA loop."""

from collections.abc import Callable
from dataclasses import replace as _replace

from mohh.search.llamea.contracts import (
    Candidate,
    CandidateFingerprint,
    EvaluateCohort,
    validated_score,
)
from mohh.search.llamea.feedback import FeedbackArtifact, add_repair_context
from mohh.search.llamea.models import LLaMEAConfig
from mohh.search.llamea.proposal_notes import mechanism
from mohh.search.llamea.state import LLaMEASearchState
from mohh.search.llamea.transitions import advance_state


def _with_prompt_history(
    artifact: FeedbackArtifact,
    state: LLaMEASearchState[Candidate],
    config: LLaMEAConfig,
) -> FeedbackArtifact:
    """Attach recent attempt outcomes and the last failure, when enabled."""
    if not config.prompt_history:
        return artifact
    entries: list[str] = []
    families = state.operator_families
    notes = (state.generation_state or {}).get("proposal_notes", ())
    start = max(0, len(state.accepted) - config.prompt_history)
    for index in range(start, len(state.accepted)):
        accepted = state.accepted[index]
        # The prompt for iteration i+1 carries the comparison from iteration i.
        comparison = (
            state.feedback[index + 1] if index + 1 < len(state.feedback) else artifact
        )
        proposal_id = f"llamea:proposal:{index + 1}"
        family = families[index] if index < len(families) else "unknown"
        outcome = "accepted" if accepted else "rejected"
        entry = f"iter {index + 1}: {family}"
        if isinstance(notes, (tuple, list)) and index < len(notes):
            description = mechanism(notes[index])
            if description:
                entry += f" [{description}]"
        values = comparison.values
        if len(values) == 2 and proposal_id in values:
            proposal = values[proposal_id]
            incumbent = next(v for k, v in values.items() if k != proposal_id)
            entry += (
                f" incumbent={incumbent:.6g} proposal={proposal:.6g}"
                f" delta={proposal - incumbent:+.6g}"
            )
        entries.append(f"{entry} {outcome}")
    history = tuple(entries)
    last_error = None
    if (
        state.generation_failures
        and state.generation_failures[-1].iteration == state.completed_iterations
    ):
        failure = state.generation_failures[-1]
        last_error = (
            f"iter {failure.iteration + 1}: {failure.stage} {failure.cause_type}"
        )
    return _replace(artifact, history=history, last_error=last_error)


def _restore_repair_context(
    artifact: FeedbackArtifact,
    state: LLaMEASearchState[Candidate],
    iteration: int,
) -> FeedbackArtifact:
    for failure in reversed(state.generation_failures):
        if (
            failure.iteration == iteration
            and failure.response_received
            and failure.stage in ("validation", "parsing")
        ):
            return add_repair_context(
                artifact,
                failure.stage,
                failure.cause_type,
                response_received=True,
            )
    return artifact


def _accept_or_reject(
    state: LLaMEASearchState[Candidate],
    proposal: Candidate,
    proposal_id: str,
    feedback: FeedbackArtifact,
    scores: tuple[float, float],
    config: LLaMEAConfig,
    fingerprint: CandidateFingerprint[Candidate],
    evaluate: EvaluateCohort[Candidate],
    generator: Callable[..., object],
) -> LLaMEASearchState[Candidate]:
    current_score = validated_score(scores[0], "current score")
    proposal_score = validated_score(scores[1], "proposal score")
    accepted = proposal_score < current_score or (
        config.accept_equal and proposal_score == current_score
    )
    incumbent, incumbent_id, score = (
        (proposal, proposal_id, proposal_score)
        if accepted
        else (state.incumbent, state.incumbent_id, current_score)
    )
    return advance_state(
        state,
        proposal,
        feedback,
        accepted,
        incumbent,
        incumbent_id,
        score,
        fingerprint,
        evaluate,
        generator,
    )
