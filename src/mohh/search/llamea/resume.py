"""Validate and restore resumable LLaMEA component state."""

from collections.abc import Callable, Mapping
from typing import TypeVar

from mohh.search.llamea.checkpoint_validation import (
    expected_evaluator_state,
    validate_resume_identity,
)
from mohh.search.llamea.contracts import CandidateFingerprint, EvaluateCohort
from mohh.search.llamea.generation import restore_generator, snapshot_generator
from mohh.search.llamea.models import LLaMEAConfig
from mohh.search.llamea.state import LLaMEASearchState

Candidate = TypeVar("Candidate")


def restore_state(
    initial: Candidate,
    config: LLaMEAConfig,
    fingerprint: CandidateFingerprint[Candidate],
    evaluate: EvaluateCohort[Candidate],
    state: LLaMEASearchState[Candidate],
    generate: Callable[..., object],
) -> LLaMEASearchState[Candidate]:
    """Restore both components after validating their shared checkpoint."""
    validate_resume_identity(initial, config, fingerprint, state)
    restore = getattr(evaluate, "restore_state", None)
    _validate_evaluator_checkpoint(evaluate, restore, state, fingerprint)
    _apply_checkpoint_state(evaluate, restore, generate, state)
    return state


def _validate_evaluator_checkpoint(
    evaluate: EvaluateCohort[Candidate],
    restore: object,
    state: LLaMEASearchState[Candidate],
    fingerprint: CandidateFingerprint[Candidate],
) -> None:
    snapshot = getattr(evaluate, "snapshot_state", None)
    if state.evaluator_state is None:
        if callable(snapshot):
            raise ValueError("checkpoint is missing the stateful evaluator snapshot")
        return
    if not callable(restore):
        raise ValueError("evaluator cannot restore checkpoint state")
    validate = getattr(evaluate, "validate_search_checkpoint", None)
    if callable(validate):
        fingerprints, cohort = expected_evaluator_state(state, fingerprint)
        validate(
            state.evaluator_state,
            fingerprints,
            cohort,
            state.incumbent_id,
            state.incumbent_score,
        )


def _apply_checkpoint_state(
    evaluate: EvaluateCohort[Candidate],
    restore: object,
    generate: Callable[..., object],
    state: LLaMEASearchState[Candidate],
) -> None:
    generator_before = snapshot_generator(generate)
    evaluator_before = evaluator_snapshot(evaluate)
    try:
        if state.evaluator_state is not None:
            assert callable(restore)
            restore(state.evaluator_state)
        restore_generator(generate, state.generation_state)
    except Exception as error:
        _rollback_restore(restore, evaluator_before, generate, generator_before, error)
        raise


def _rollback_restore(
    restore_evaluator: object,
    evaluator_state: Mapping[str, object] | None,
    generate: Callable[..., object],
    generator_state: Mapping[str, object] | None,
    failure: Exception,
) -> None:
    if callable(restore_evaluator) and evaluator_state is not None:
        _try_rollback(lambda: restore_evaluator(evaluator_state), failure)
    if generator_state is not None:
        _try_rollback(lambda: restore_generator(generate, generator_state), failure)


def _try_rollback(rollback: Callable[[], object], failure: Exception) -> None:
    try:
        rollback()
    except Exception as rollback_error:
        failure.add_note(f"LLaMEA checkpoint rollback failed: {rollback_error}")


def evaluator_snapshot(
    evaluate: EvaluateCohort[Candidate],
) -> Mapping[str, object] | None:
    """Capture optional evaluator state for a generation boundary."""
    snapshot = getattr(evaluate, "transition_snapshot", None) or getattr(
        evaluate, "snapshot_state", None
    )
    if not callable(snapshot):
        return None
    value = snapshot()
    if value is not None and not isinstance(value, Mapping):
        raise ValueError("evaluator checkpoint state must be a mapping")
    return value
