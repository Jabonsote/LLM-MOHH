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
    for index, accepted in enumerate(state.accepted):
        score = (
            state.scores[index + 1]
            if index + 1 < len(state.scores)
            else state.incumbent_score
        )
        family = families[index] if index < len(families) else "unknown"
        outcome = "accepted" if accepted else "rejected"
        entries.append(f"iter {index + 1}: {family} mean_rank={score:.6g} {outcome}")
    history = tuple(entries[-config.prompt_history :])
    last_error = None
    if state.generation_failures:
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
