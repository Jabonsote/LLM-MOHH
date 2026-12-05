"""Checkpoint data models."""

from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Mapping

from mohh.search.ge.core import Individual
from mohh.search.ge.models import GESearchConfig, GEVariationEvent


@dataclass(frozen=True)
class CheckpointIdentity:
    """Identity required to resume an experiment safely."""

    experiment_id: str
    protocol_version: str = "ge-2"

    def __post_init__(self) -> None:
        if not isinstance(self.experiment_id, str) or not self.experiment_id.strip():
            raise ValueError("checkpoint identity experiment ID is required")
        if (
            not isinstance(self.protocol_version, str)
            or not self.protocol_version.strip()
        ):
            raise ValueError("checkpoint identity values are required")


@dataclass(frozen=True)
class CheckpointState:
    """Minimal resumable state owned by the checkpoint adapter."""

    generation: int
    population: tuple[Individual, ...]
    rng_state: Mapping[str, Any]
    evaluations: int = 0
    completed_tasks: tuple[str, ...] = ()
    pending_tasks: tuple[str, ...] = ()
    variation_events: tuple[GEVariationEvent, ...] = ()
    seed: int | None = None
    codon_values: int | None = None
    search_config: GESearchConfig | None = None
    grammar_fingerprint: str | None = None
    evaluation_state: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        _validate_state(self)
        object.__setattr__(self, "rng_state", _freeze(self.rng_state))
        if self.evaluation_state is not None:
            object.__setattr__(self, "evaluation_state", _freeze(self.evaluation_state))
        if set(self.completed_tasks) & set(self.pending_tasks):
            raise ValueError("checkpoint tasks cannot be completed and pending")


def _validate_state(state: CheckpointState) -> None:
    if not isinstance(state.generation, int) or isinstance(state.generation, bool):
        raise ValueError("checkpoint generation must be an integer")
    if state.generation < 0:
        raise ValueError("checkpoint generation must be non-negative")
    if not isinstance(state.evaluations, int) or isinstance(state.evaluations, bool):
        raise ValueError("checkpoint evaluations must be an integer")
    if state.evaluations < 0:
        raise ValueError("checkpoint evaluations must be non-negative")
    if not state.population:
        raise ValueError("checkpoint population must not be empty")
    if not isinstance(state.rng_state, Mapping):
        raise ValueError("checkpoint RNG state must be a mapping")
    if state.evaluation_state is not None and not isinstance(
        state.evaluation_state, Mapping
    ):
        raise ValueError("checkpoint evaluator state must be a mapping")
    _validate_seed(state.seed)
    _validate_codon_values(state.codon_values)
    _validate_search_identity(state)
    tasks = (*state.completed_tasks, *state.pending_tasks)
    if not all(isinstance(item, str) for item in tasks):
        raise ValueError("checkpoint tasks must be strings")
    if any(not isinstance(event, GEVariationEvent) for event in state.variation_events):
        raise ValueError("checkpoint variation events are invalid")
    _validate_variation_history(state)


def _validate_search_identity(state: CheckpointState) -> None:
    if state.search_config is not None and not isinstance(
        state.search_config, GESearchConfig
    ):
        raise ValueError("checkpoint search configuration is invalid")
    if state.search_config is not None and state.generation > (
        state.search_config.generations
    ):
        raise ValueError("checkpoint generation exceeds its original budget")
    if state.grammar_fingerprint is not None and (
        not isinstance(state.grammar_fingerprint, str)
        or len(state.grammar_fingerprint) != 64
        or any(char not in "0123456789abcdef" for char in state.grammar_fingerprint)
    ):
        raise ValueError("checkpoint grammar fingerprint is invalid")


def _validate_variation_history(state: CheckpointState) -> None:
    generations = tuple(event.generation for event in state.variation_events)
    if generations != tuple(range(state.generation)):
        raise ValueError("checkpoint variation history is incomplete or unordered")


def _validate_seed(seed: int | None) -> None:
    if seed is not None and (type(seed) is not int or seed < 0):
        raise ValueError("checkpoint seed must be a non-negative integer")


def _validate_codon_values(codon_values: int | None) -> None:
    if codon_values is not None and (type(codon_values) is not int or codon_values < 1):
        raise ValueError("checkpoint codon values must be positive")


def _freeze(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_freeze(item) for item in value)
    if isinstance(value, tuple):
        return tuple(_freeze(item) for item in value)
    return value
