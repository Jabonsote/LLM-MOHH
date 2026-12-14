"""Validation and immutable copying for GE generation snapshots."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Any, Protocol

from mohh.search.ge.configuration import GESearchConfig
from mohh.search.ge.core import Individual


class _GenerationEvent(Protocol):
    @property
    def generation(self) -> int: ...


class SnapshotLike(Protocol):
    @property
    def generation(self) -> int: ...

    @property
    def evaluations(self) -> int: ...

    @property
    def population(self) -> Sequence[Individual]: ...

    @property
    def variation_events(self) -> Sequence[_GenerationEvent]: ...

    @property
    def seed(self) -> int | None: ...

    @property
    def codon_values(self) -> int | None: ...

    @property
    def search_config(self) -> GESearchConfig | None: ...

    @property
    def grammar_fingerprint(self) -> str | None: ...


def validate_snapshot(snapshot: SnapshotLike) -> None:
    _validate_metadata(snapshot)
    _validate_population(snapshot.population)
    if snapshot.search_config is not None and len(snapshot.population) != (
        snapshot.search_config.population_size
    ):
        raise ValueError(
            "snapshot population size must match the configured population"
        )
    if len(snapshot.variation_events) != snapshot.generation:
        raise ValueError("snapshot variation history is incomplete")
    if tuple(event.generation for event in snapshot.variation_events) != tuple(
        range(snapshot.generation)
    ):
        raise ValueError("snapshot variation history is not ordered")


def _validate_metadata(snapshot: SnapshotLike) -> None:
    if type(snapshot.generation) is not int or snapshot.generation < 0:
        raise ValueError("snapshot generation must be non-negative")
    if type(snapshot.evaluations) is not int or snapshot.evaluations < 0:
        raise ValueError("snapshot evaluations must be non-negative")
    if not snapshot.population or any(
        not isinstance(item, Individual) for item in snapshot.population
    ):
        raise ValueError("snapshot population must contain individuals")
    _validate_optional_metadata(snapshot)


def _validate_optional_metadata(snapshot: SnapshotLike) -> None:
    if snapshot.seed is not None and (
        type(snapshot.seed) is not int or snapshot.seed < 0
    ):
        raise ValueError("snapshot seed must be a non-negative integer")
    if snapshot.codon_values is not None and (
        type(snapshot.codon_values) is not int or snapshot.codon_values < 1
    ):
        raise ValueError("snapshot codon values must be positive")
    if snapshot.search_config is not None and not isinstance(
        snapshot.search_config, GESearchConfig
    ):
        raise ValueError("snapshot search configuration is invalid")
    _validate_grammar_fingerprint(snapshot.grammar_fingerprint)
    _validate_generation_budget(snapshot)


def _validate_grammar_fingerprint(fingerprint: str | None) -> None:
    if fingerprint is not None and (
        not isinstance(fingerprint, str)
        or len(fingerprint) != 64
        or any(char not in "0123456789abcdef" for char in fingerprint)
    ):
        raise ValueError("snapshot grammar fingerprint is invalid")


def _validate_generation_budget(snapshot: SnapshotLike) -> None:
    if snapshot.search_config is not None and snapshot.generation > (
        snapshot.search_config.generations
    ):
        raise ValueError("snapshot generation exceeds its original budget")


def _validate_population(population: Sequence[Individual]) -> None:
    if any(
        item.fitness is None
        or not math.isfinite(item.fitness)
        or item.mapping.genome != item.genome
        for item in population
    ):
        raise ValueError("snapshot population must be evaluated and consistent")


def freeze(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({key: freeze(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(freeze(item) for item in value)
    if isinstance(value, tuple):
        return tuple(freeze(item) for item in value)
    return value
