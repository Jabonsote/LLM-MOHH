"""Acceptance transition and repair-context helpers for the LLaMEA loop."""

from collections.abc import Callable, Mapping
from dataclasses import replace as _replace

from mohh.search.llamea.contracts import (
    Candidate,
    CandidateFingerprint,
    EvaluateCohort,
    validated_score,
)
from mohh.search.llamea.feedback import FeedbackArtifact, add_repair_context
from mohh.search.llamea.history_trace import Trace
from mohh.search.llamea.models import LLaMEAConfig
from mohh.search.llamea.proposal_notes import mechanism
from mohh.search.llamea.state import LLaMEASearchState
from mohh.search.llamea.transitions import advance_state


def _with_prompt_history(  # noqa: C901 - formats one bounded prompt history
    artifact: FeedbackArtifact,
    state: LLaMEASearchState[Candidate],
    config: LLaMEAConfig,
) -> FeedbackArtifact:
    """Attach recent attempt outcomes and the last failure, when enabled."""
    if not config.prompt_history:
        return artifact
    entries: list[str] = []
    generation = state.generation_state or {}
    notes = generation.get("proposal_notes", ())
    contexts = generation.get("proposal_contexts", ())
    end = len(state.accepted)
    start = max(0, end - config.prompt_history)
    for index in range(start, end):
        accepted = state.accepted[index]
        # The prompt for iteration i+1 carries the comparison from iteration i.
        comparison = (
            state.feedback[index + 1] if index + 1 < len(state.feedback) else artifact
        )
        proposal_id = f"llamea:proposal:{index + 1}"
        outcome = "accepted" if accepted else "rejected"
        strategy = "unknown"
        if isinstance(contexts, (tuple, list, Trace)) and index < len(contexts):
            context = contexts[index]
            if isinstance(context, Mapping):
                strategy = str(context.get("strategy", "unknown"))
        entry = f"proposal={proposal_id}; {strategy}; decision={outcome}"
        values = comparison.values
        if index < end - 1 and len(values) == 2 and proposal_id in values:
            incumbent = next(v for k, v in values.items() if k != proposal_id)
            entry += f"; delta={values[proposal_id] - incumbent:+.6g}"
        if isinstance(notes, (tuple, list, Trace)) and index < len(notes):
            note = notes[index]
            if isinstance(note, Mapping):
                description = mechanism(note)
                modification = str(note.get("modification", ""))
                behavior = str(note.get("behavior", ""))
                if note.get("source_mechanism"):
                    entry += f"; source={str(note['source_mechanism'])[:65]}"
                if description:
                    entry += f"; mechanism={description[:120]}"
                if behavior:
                    entry += f"; behavior={behavior[:100]}"
                if modification:
                    entry += f"; modification={modification[:240]}"
        entry = entry[:512]
        entries.append(entry)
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
    failures = state.current_failures(iteration)
    truncations = sum(f.cause_type == "LLM_TRUNCATED" for f in failures)
    if truncations:
        artifact = _replace(artifact, truncated=True, truncation_retries=truncations)
    for failure in reversed(failures):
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
