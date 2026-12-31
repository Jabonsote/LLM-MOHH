"""Acceptance transition and repair-context helpers for the LLaMEA loop."""

from collections.abc import Callable, Mapping, Sequence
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
    if isinstance(notes, (tuple, list, Trace)) and artifact.policy == "ranking":
        rejected_decisions = _recent_rejected_decisions(notes, state.accepted)
        competitive_change = _competitive_change(artifact, notes)
        artifact = _replace(
            artifact,
            incumbent_change=_winning_change(state.incumbent_id, notes),
            rejected_decisions=rejected_decisions,
            competitive_change=competitive_change,
        )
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
                modification = str(note.get("modification", ""))
                behavior = str(note.get("behavior", ""))
                if (
                    index == end - 1
                    and note.get("behavior_sha256")
                    and (
                        "Probe match" in behavior
                        or "proposed earlier" in behavior
                        or "Synthetic outputs match" in behavior
                    )
                ):
                    for previous in range(index):
                        old = notes[previous]
                        if (
                            isinstance(old, Mapping)
                            and old.get("behavior_sha256") == note["behavior_sha256"]
                        ):
                            verdict = (
                                "accepted" if state.accepted[previous] else "rejected"
                            )
                            change = old.get("modification") or mechanism(old)
                            behavior += (
                                f" Probe match with iteration {previous + 1} "
                                f"({verdict}). Earlier change: {change}"
                            )
                            break
                if modification:
                    entry += f"; modification={modification}"
                if behavior:
                    entry += f"; behavior={behavior}"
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


def _winning_change(
    incumbent_id: str, notes: Sequence[Mapping[str, object]]
) -> str:
    note = next(
        (
            item
            for item in notes
            if isinstance(item, Mapping) and item.get("proposal_id") == incumbent_id
        ),
        None,
    )
    if note is None:
        number = incumbent_id.removeprefix("llamea:proposal:")
        if not number.isdecimal() or not 1 <= int(number) <= len(notes):
            return ""
        note = notes[int(number) - 1]
    change = note.get("modification") if isinstance(note, Mapping) else None
    if not change:
        return ""
    return (
        f"CURRENT INCUMBENT — proposal_id={incumbent_id}\nModification: {change}\n"
        "The operator won locally. This change's contribution is unverified."
    )


def _recent_rejected_decisions(
    notes: Sequence[Mapping[str, object]], accepted: Sequence[bool]
) -> tuple[str, ...]:
    decisions = []
    for index, was_accepted in enumerate(accepted):
        if was_accepted or index >= len(notes) or not isinstance(notes[index], Mapping):
            continue
        note = notes[index]
        change = str(note.get("modification", "")).strip()
        if change:
            proposal_id = str(note.get("proposal_id", f"llamea:proposal:{index + 1}"))
            decisions.append(f"{proposal_id}: {change}")
    return tuple(decisions[-3:])


def _competitive_change(
    artifact: FeedbackArtifact, notes: Sequence[Mapping[str, object]]
) -> str:
    if artifact.accepted is not False or len(artifact.values) != 2:
        return ""
    if not artifact.incumbent_id or not artifact.proposal_id:
        return ""
    delta = (
        artifact.values[artifact.proposal_id] - artifact.values[artifact.incumbent_id]
    )
    if delta != 0:
        return ""
    note = next(
        (
            item
            for item in notes
            if isinstance(item, Mapping)
            and item.get("proposal_id") == artifact.proposal_id
        ),
        None,
    )
    return (
        str(note.get("modification", "")).strip() if isinstance(note, Mapping) else ""
    )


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
            and failure.stage in ("validation", "parsing")
            and (
                failure.response_received
                or failure.cause_type
                in {"SandboxedOperatorError", "SandboxTimeout", "SandboxUnavailable"}
            )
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
