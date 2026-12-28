"""Validated resumable state for boundary-based LLaMEA execution."""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Generic, TypeVar

from mohh.search.llamea.evaluation_state import FrontView
from mohh.search.llamea.failure import (
    ProposalGenerationFailure as ProposalGenerationFailure,
)
from mohh.search.llamea.feedback import FeedbackArtifact
from mohh.search.llamea.history_trace import Trace
from mohh.search.llamea.state_validation import (
    validate_counts,
    validate_failures,
    validate_identity,
    validate_scores,
    validate_trace,
)

Candidate = TypeVar("Candidate")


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
    candidate_fingerprints: tuple[str, ...] | Trace[str]
    scores: tuple[float, ...] | Trace[float]
    accepted: tuple[bool, ...] | Trace[bool]
    proposals: tuple[Candidate, ...] | Trace[Candidate]
    feedback: tuple[FeedbackArtifact, ...] | Trace[FeedbackArtifact]
    evaluator_state: Mapping[str, object] | None = None
    generation_state: Mapping[str, object] | None = None
    generation_retries: int | None = 0
    generation_failures: tuple[ProposalGenerationFailure, ...] = ()
    proposal_strategy_seed: int | None = None
    operator_families: tuple[str, ...] = ()
    # Local cohort score recorded when the incumbent last changed.
    best_score: float = float("inf")
    # Iteration of the last accepted incumbent, used by patience.
    best_iteration: int = 0

    def current_failures(self, iteration: int) -> tuple[ProposalGenerationFailure, ...]:
        """Validated traces use contiguous zero-based retry ordinals."""
        failures = self.generation_failures
        if not failures or failures[-1].iteration != iteration:
            return ()
        return failures[-(failures[-1].retry + 1) :]

    def __post_init__(self) -> None:
        validate_counts(self)
        validate_identity(self)
        validate_scores(self)
        validate_trace(self)
        validate_failures(self)
        if (
            isinstance(self.best_score, bool)
            or not isinstance(self.best_score, (int, float))
            or self.best_score < 0
        ):
            raise ValueError("best score must be a non-negative number")
        if type(self.best_iteration) is not int or self.best_iteration < 0:
            raise ValueError("best iteration must be a non-negative integer")
        if any(
            not isinstance(family, str) or not family.strip()
            for family in self.operator_families
        ):
            raise ValueError("operator families must be nonempty strings")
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


def _freeze(value: object) -> object:
    if isinstance(value, FrontView):
        return value
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    return value
