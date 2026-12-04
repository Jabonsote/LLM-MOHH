"""State transitions and checkpoint boundaries for LLaMEA search."""

from collections.abc import Callable, Mapping
from typing import TypeVar

from mohh.search.llamea.contracts import (
    CandidateFingerprint,
    EvaluateCohort,
    candidate_fingerprint,
    score_cohort,
)
from mohh.search.llamea.feedback import FeedbackArtifact
from mohh.search.llamea.generation import restore_generator, snapshot_generator
from mohh.search.llamea.models import LLaMEAConfig
from mohh.search.llamea.state import LLaMEASearchState

Candidate = TypeVar("Candidate")


def initial_state(
    initial: Candidate,
    config: LLaMEAConfig,
    fingerprint: CandidateFingerprint[Candidate],
    evaluate: EvaluateCohort[Candidate],
    generate: Callable[..., object],
) -> LLaMEASearchState[Candidate]:
    identity = candidate_fingerprint(fingerprint, initial)
    score = score_cohort((initial,), ("llamea:initial",), fingerprint, evaluate)[0]
    return LLaMEASearchState(
        config.iterations,
        config.accept_equal,
        initial,
        identity,
        0,
        initial,
        "llamea:initial",
        score,
        (identity,),
        (score,),
        (),
        (),
        (),
        evaluator_snapshot(evaluate),
        snapshot_generator(generate),
    )


def advance_state(
    state: LLaMEASearchState[Candidate],
    proposal: Candidate,
    artifact: FeedbackArtifact,
    accepted: bool,
    incumbent: Candidate,
    incumbent_id: str,
    score: float,
    fingerprint: CandidateFingerprint[Candidate],
    evaluate: EvaluateCohort[Candidate],
    generate: Callable[..., object],
) -> LLaMEASearchState[Candidate]:
    return LLaMEASearchState(
        state.target_iterations,
        state.accept_equal,
        state.initial_candidate,
        state.initial_fingerprint,
        state.completed_iterations + 1,
        incumbent,
        incumbent_id,
        score,
        (*state.candidate_fingerprints, candidate_fingerprint(fingerprint, proposal)),
        (*state.scores, score),
        (*state.accepted, accepted),
        (*state.proposals, proposal),
        (*state.feedback, artifact),
        evaluator_snapshot(evaluate),
        snapshot_generator(generate),
    )


def restore_state(
    initial: Candidate,
    config: LLaMEAConfig,
    fingerprint: CandidateFingerprint[Candidate],
    evaluate: EvaluateCohort[Candidate],
    state: LLaMEASearchState[Candidate],
    generate: Callable[..., object],
) -> LLaMEASearchState[Candidate]:
    _validate_resume_identity(initial, config, fingerprint, state)
    restore = getattr(evaluate, "restore_state", None)
    snapshot = getattr(evaluate, "snapshot_state", None)
    if state.evaluator_state is not None:
        if not callable(restore):
            raise ValueError("evaluator cannot restore checkpoint state")
        restore(state.evaluator_state)
    elif callable(snapshot):
        raise ValueError("checkpoint is missing the stateful evaluator snapshot")
    restore_generator(generate, state.generation_state)
    return state


def _validate_resume_identity(
    initial: Candidate,
    config: LLaMEAConfig,
    fingerprint: CandidateFingerprint[Candidate],
    state: LLaMEASearchState[Candidate],
) -> None:
    if (
        state.target_iterations != config.iterations
        or state.accept_equal != config.accept_equal
    ):
        raise ValueError("LLaMEA checkpoint configuration does not match")
    candidates = (initial, *state.proposals)
    if any(
        candidate_fingerprint(fingerprint, candidate) != expected
        for candidate, expected in zip(
            candidates, state.candidate_fingerprints, strict=True
        )
    ):
        raise ValueError("LLaMEA checkpoint candidate fingerprints do not match")
    accepted = [index + 1 for index, value in enumerate(state.accepted) if value]
    incumbent_index = accepted[-1] if accepted else 0
    if (
        candidate_fingerprint(fingerprint, state.incumbent)
        != state.candidate_fingerprints[incumbent_index]
    ):
        raise ValueError("LLaMEA checkpoint incumbent content does not match")


def evaluator_snapshot(
    evaluate: EvaluateCohort[Candidate],
) -> Mapping[str, object] | None:
    snapshot = getattr(evaluate, "snapshot_state", None)
    if not callable(snapshot):
        return None
    value = snapshot()
    if value is not None and not isinstance(value, Mapping):
        raise ValueError("evaluator checkpoint state must be a mapping")
    return value
