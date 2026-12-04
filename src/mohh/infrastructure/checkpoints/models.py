"""Checkpoint data models."""

from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Mapping

from mohh.search.ge.core import Individual
from mohh.search.ge.models import GEVariationEvent


@dataclass(frozen=True)
class CheckpointIdentity:
    """Identity required to resume an experiment safely."""

    experiment_id: str
    protocol_version: str = "ge-1"

    def __post_init__(self) -> None:
        if not self.experiment_id or not self.protocol_version:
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

    def __post_init__(self) -> None:
        if not isinstance(self.generation, int) or isinstance(self.generation, bool):
            raise ValueError("checkpoint generation must be an integer")
        if self.generation < 0:
            raise ValueError("checkpoint generation must be non-negative")
        if not isinstance(self.evaluations, int) or isinstance(self.evaluations, bool):
            raise ValueError("checkpoint evaluations must be an integer")
        if self.evaluations < 0:
            raise ValueError("checkpoint evaluations must be non-negative")
        if not self.population:
            raise ValueError("checkpoint population must not be empty")
        if not isinstance(self.rng_state, Mapping):
            raise ValueError("checkpoint RNG state must be a mapping")
        object.__setattr__(self, "rng_state", _freeze(self.rng_state))
        if set(self.completed_tasks) & set(self.pending_tasks):
            raise ValueError("checkpoint tasks cannot be completed and pending")


def _freeze(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_freeze(item) for item in value)
    if isinstance(value, tuple):
        return tuple(_freeze(item) for item in value)
    return value
