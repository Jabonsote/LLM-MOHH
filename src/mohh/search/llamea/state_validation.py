"""Cross-field validation for the resumable LLaMEA search state."""

from __future__ import annotations

import math
from typing import Any

from mohh.search.llamea.failure import ProposalGenerationFailure
from mohh.search.llamea.feedback import FeedbackArtifact
from mohh.search.llamea.history_trace import Trace


def validate_counts(state: Any) -> None:
    if type(state.target_iterations) is not int or state.target_iterations < 1:
        raise ValueError("LLaMEA checkpoint target must be positive")
    if type(state.accept_equal) is not bool:
        raise ValueError("LLaMEA checkpoint acceptance policy must be boolean")
    if (
        type(state.completed_iterations) is not int
        or not 0 <= state.completed_iterations <= state.target_iterations
    ):
        raise ValueError("LLaMEA checkpoint progress is outside its budget")
    if any(
        not isinstance(value, (tuple, Trace))
        for value in (
            state.candidate_fingerprints,
            state.scores,
            state.accepted,
            state.proposals,
            state.feedback,
        )
    ):
        raise ValueError("LLaMEA checkpoint traces must be immutable tuples")


def validate_identity(state: Any) -> None:
    if not isinstance(state.initial_fingerprint, str) or not state.initial_fingerprint:
        raise ValueError("LLaMEA initial fingerprint is required")
    if not isinstance(state.incumbent_id, str) or not state.incumbent_id:
        raise ValueError("LLaMEA incumbent identity is required")
    if len(state.candidate_fingerprints) != state.completed_iterations + 1:
        raise ValueError("LLaMEA checkpoint fingerprints are incomplete")
    if state.candidate_fingerprints[0] != state.initial_fingerprint:
        raise ValueError("LLaMEA initial fingerprint is inconsistent")
    if any(
        not isinstance(item, str) or not item for item in state.candidate_fingerprints
    ):
        raise ValueError("LLaMEA candidate fingerprints must be nonempty")
    if state.incumbent_id != _incumbent_id(state.accepted):
        raise ValueError("LLaMEA checkpoint incumbent identity is inconsistent")


def validate_scores(state: Any) -> None:
    if len(state.scores) != state.completed_iterations + 1:
        raise ValueError("LLaMEA checkpoint scores are incomplete")
    if any(
        isinstance(score, bool)
        or not isinstance(score, (int, float))
        or not math.isfinite(score)
        for score in state.scores
    ):
        raise ValueError("LLaMEA checkpoint scores must be finite")
    if (
        isinstance(state.incumbent_score, bool)
        or not isinstance(state.incumbent_score, (int, float))
        or not math.isfinite(state.incumbent_score)
    ):
        raise ValueError("LLaMEA checkpoint incumbent score must be finite")
    if state.incumbent_score != state.scores[-1]:
        raise ValueError("LLaMEA checkpoint incumbent score is inconsistent")


def validate_trace(state: Any) -> None:
    if len(state.accepted) != state.completed_iterations:
        raise ValueError("LLaMEA checkpoint acceptance trace is incomplete")
    if any(type(value) is not bool for value in state.accepted):
        raise ValueError("LLaMEA checkpoint acceptance values must be boolean")
    if len(state.proposals) != state.completed_iterations:
        raise ValueError("LLaMEA checkpoint proposal trace is incomplete")
    if len(state.feedback) != state.completed_iterations:
        raise ValueError("LLaMEA checkpoint feedback trace is incomplete")
    if any(not isinstance(item, FeedbackArtifact) for item in state.feedback):
        raise ValueError("LLaMEA checkpoint feedback artifacts are invalid")


def validate_failures(state: Any) -> None:
    if state.generation_retries is not None and (
        type(state.generation_retries) is not int or state.generation_retries < 0
    ):
        raise ValueError("LLaMEA generation retry policy is invalid")
    if not isinstance(state.generation_failures, tuple) or any(
        not isinstance(item, ProposalGenerationFailure)
        for item in state.generation_failures
    ):
        raise ValueError("LLaMEA generation failures are invalid")
    retries_by_iteration: dict[int, int] = {}
    previous_iteration = -1
    for failure in state.generation_failures:
        if (
            failure.iteration > state.completed_iterations
            or failure.iteration >= state.target_iterations
        ):
            raise ValueError("proposal failure refers to an unattempted iteration")
        if failure.iteration < previous_iteration:
            raise ValueError("proposal failure history is out of order")
        expected_retry = retries_by_iteration.get(failure.iteration, 0)
        if failure.retry != expected_retry:
            raise ValueError("proposal failure retry sequence is inconsistent")
        retries_by_iteration[failure.iteration] = expected_retry + 1
        previous_iteration = failure.iteration


def _incumbent_id(accepted: tuple[bool, ...] | Trace[bool]) -> str:
    for i in range(len(accepted) - 1, -1, -1):
        if accepted[i]:
            return f"llamea:proposal:{i + 1}"
    return "llamea:initial"
