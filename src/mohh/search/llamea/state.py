"""Validated resumable state for boundary-based LLaMEA execution."""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Generic, TypeVar

from mohh.search.llamea.feedback import FeedbackArtifact

Candidate = TypeVar("Candidate")


@dataclass(frozen=True)
class ProposalGenerationFailure:
    """A failed candidate parse/validation attempt; it has no score."""

    iteration: int
    retry: int
    stage: str
    cause_type: str
    request_id: str | None = None
    response_received: bool = False
    retryable: bool | None = None

    def __post_init__(self) -> None:
        if type(self.iteration) is not int or self.iteration < 0:
            raise ValueError("proposal failure iteration must be non-negative")
        if type(self.retry) is not int or self.retry < 0:
            raise ValueError("proposal failure retry must be non-negative")
        if self.stage not in ("validation", "parsing", "provider"):
            raise ValueError("proposal failure stage is invalid")
        if not isinstance(self.cause_type, str) or not self.cause_type:
            raise ValueError("proposal failure cause type is required")
        if self.request_id is not None and (
            not isinstance(self.request_id, str) or not self.request_id.strip()
        ):
            raise ValueError("proposal failure request identity is invalid")
        if type(self.response_received) is not bool:
            raise ValueError("proposal failure response status must be boolean")
        if self.retryable is not None and type(self.retryable) is not bool:
            raise ValueError("proposal failure retryable status must be boolean")
        if self.response_received and self.request_id is None:
            raise ValueError("received response requires a request identity")


@dataclass(frozen=True)
class LLaMEASearchState(Generic[Candidate]):
    """State after the initial evaluation or a complete search iteration."""

    target_iterations: int
    accept_equal: bool
    initial_candidate: Candidate
    initial_fingerprint: str
    completed_iterations: int
    incumbent: Candidate
    incumbent_id: str
    incumbent_score: float
    candidate_fingerprints: tuple[str, ...]
    scores: tuple[float, ...]
    accepted: tuple[bool, ...]
    proposals: tuple[Candidate, ...]
    feedback: tuple[FeedbackArtifact, ...]
    evaluator_state: Mapping[str, object] | None = None
    generation_state: Mapping[str, object] | None = None
    generation_retries: int = 0
    generation_failures: tuple[ProposalGenerationFailure, ...] = ()
    proposal_strategy_seed: int | None = None

    def __post_init__(self) -> None:
        self._validate_counts()
        self._validate_identity()
        self._validate_scores()
        self._validate_trace()
        self._validate_failures()
        if self.proposal_strategy_seed is not None and (
            type(self.proposal_strategy_seed) is not int
            or self.proposal_strategy_seed < 0
        ):
            raise ValueError("LLaMEA proposal strategy seed must be non-negative")
        if self.evaluator_state is not None:
            if not isinstance(self.evaluator_state, Mapping):
                raise ValueError("LLaMEA evaluator checkpoint must be a mapping")
            object.__setattr__(self, "evaluator_state", _freeze(self.evaluator_state))
        if self.generation_state is not None:
            if not isinstance(self.generation_state, Mapping):
                raise ValueError("LLaMEA generator checkpoint must be a mapping")
            if any(not isinstance(key, str) for key in self.generation_state):
                raise ValueError("LLaMEA generator checkpoint keys must be strings")
            object.__setattr__(self, "generation_state", _freeze(self.generation_state))

    def _validate_counts(self) -> None:
        if type(self.target_iterations) is not int or self.target_iterations < 1:
            raise ValueError("LLaMEA checkpoint target must be positive")
        if type(self.accept_equal) is not bool:
            raise ValueError("LLaMEA checkpoint acceptance policy must be boolean")
        if (
            type(self.completed_iterations) is not int
            or not 0 <= self.completed_iterations <= self.target_iterations
        ):
            raise ValueError("LLaMEA checkpoint progress is outside its budget")
        if any(
            not isinstance(value, tuple)
            for value in (
                self.candidate_fingerprints,
                self.scores,
                self.accepted,
                self.proposals,
                self.feedback,
            )
        ):
            raise ValueError("LLaMEA checkpoint traces must be immutable tuples")

    def _validate_identity(self) -> None:
        if (
            not isinstance(self.initial_fingerprint, str)
            or not self.initial_fingerprint
        ):
            raise ValueError("LLaMEA initial fingerprint is required")
        if not isinstance(self.incumbent_id, str) or not self.incumbent_id:
            raise ValueError("LLaMEA incumbent identity is required")
        if len(self.candidate_fingerprints) != self.completed_iterations + 1:
            raise ValueError("LLaMEA checkpoint fingerprints are incomplete")
        if self.candidate_fingerprints[0] != self.initial_fingerprint:
            raise ValueError("LLaMEA initial fingerprint is inconsistent")
        if any(
            not isinstance(item, str) or not item
            for item in self.candidate_fingerprints
        ):
            raise ValueError("LLaMEA candidate fingerprints must be nonempty")
        expected_id = _incumbent_id(self.accepted)
        if self.incumbent_id != expected_id:
            raise ValueError("LLaMEA checkpoint incumbent identity is inconsistent")

    def _validate_scores(self) -> None:
        if len(self.scores) != self.completed_iterations + 1:
            raise ValueError("LLaMEA checkpoint scores are incomplete")
        if any(
            isinstance(score, bool)
            or not isinstance(score, (int, float))
            or not math.isfinite(score)
            for score in self.scores
        ):
            raise ValueError("LLaMEA checkpoint scores must be finite")
        if (
            isinstance(self.incumbent_score, bool)
            or not isinstance(self.incumbent_score, (int, float))
            or not math.isfinite(self.incumbent_score)
        ):
            raise ValueError("LLaMEA checkpoint incumbent score must be finite")
        if self.incumbent_score != self.scores[-1]:
            raise ValueError("LLaMEA checkpoint incumbent score is inconsistent")

    def _validate_trace(self) -> None:
        if len(self.accepted) != self.completed_iterations:
            raise ValueError("LLaMEA checkpoint acceptance trace is incomplete")
        if any(type(value) is not bool for value in self.accepted):
            raise ValueError("LLaMEA checkpoint acceptance values must be boolean")
        if len(self.proposals) != self.completed_iterations:
            raise ValueError("LLaMEA checkpoint proposal trace is incomplete")
        if len(self.feedback) != self.completed_iterations:
            raise ValueError("LLaMEA checkpoint feedback trace is incomplete")
        if any(not isinstance(item, FeedbackArtifact) for item in self.feedback):
            raise ValueError("LLaMEA checkpoint feedback artifacts are invalid")

    def _validate_failures(self) -> None:
        if type(self.generation_retries) is not int or self.generation_retries < 0:
            raise ValueError("LLaMEA generation retry policy is invalid")
        if not isinstance(self.generation_failures, tuple) or any(
            not isinstance(item, ProposalGenerationFailure)
            for item in self.generation_failures
        ):
            raise ValueError("LLaMEA generation failures are invalid")
        retries_by_iteration: dict[int, int] = {}
        previous_iteration = -1
        for failure in self.generation_failures:
            if (
                failure.iteration > self.completed_iterations
                or failure.iteration >= self.target_iterations
            ):
                raise ValueError("proposal failure refers to an unattempted iteration")
            if failure.iteration < previous_iteration:
                raise ValueError("proposal failure history is out of order")
            expected_retry = retries_by_iteration.get(failure.iteration, 0)
            if failure.retry != expected_retry:
                raise ValueError("proposal failure retry sequence is inconsistent")
            retries_by_iteration[failure.iteration] = expected_retry + 1
            previous_iteration = failure.iteration


def _incumbent_id(accepted: tuple[bool, ...]) -> str:
    accepted_indices = [index for index, value in enumerate(accepted) if value]
    return (
        f"llamea:proposal:{accepted_indices[-1] + 1}"
        if accepted_indices
        else "llamea:initial"
    )


def _freeze(value: object) -> object:
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    return value
