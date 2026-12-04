"""Checkpoint data models."""

from dataclasses import dataclass
from typing import Any, Mapping

from mohh.search.ge.core import Individual
from mohh.search.ge.search import GEVariationEvent


@dataclass(frozen=True)
class CheckpointIdentity:
    """Identity required to resume an experiment safely."""

    experiment_id: str
    protocol_version: str = "ge-1"


@dataclass(frozen=True)
class CheckpointState:
    """Minimal resumable state owned by the checkpoint adapter."""

    generation: int
    population: tuple[Individual, ...]
    rng_state: Mapping[str, Any]
    completed_tasks: tuple[str, ...] = ()
    pending_tasks: tuple[str, ...] = ()
    variation_events: tuple[GEVariationEvent, ...] = ()
