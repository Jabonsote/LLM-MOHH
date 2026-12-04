"""Immutable contracts for GE configuration, events, snapshots and results."""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from mohh.search.ge.core import Individual


@dataclass(frozen=True)
class GESearchConfig:
    population_size: int = 6
    genome_length: int = 16
    generations: int = 2
    tournament_size: int = 2
    mutation_probability: float = 0.05

    def __post_init__(self) -> None:
        if self.population_size < 2 or self.genome_length < 2:
            raise ValueError("population and genome sizes must be at least two")
        if self.generations < 1:
            raise ValueError("generations must be positive")
        if not 1 <= self.tournament_size <= self.population_size:
            raise ValueError("tournament size must fit the population")
        if (
            not math.isfinite(self.mutation_probability)
            or not 0.0 <= self.mutation_probability <= 1.0
        ):
            raise ValueError("mutation probability must be between zero and one")


@dataclass(frozen=True)
class GEVariationEvent:
    generation: int
    parent_genomes: tuple[tuple[int, ...], ...]
    child_genomes: tuple[tuple[int, ...], ...]


@dataclass(frozen=True)
class GEGenerationSnapshot:
    generation: int
    population: tuple[Individual, ...]
    evaluations: int
    rng_state: Mapping[str, object]
    variation_events: tuple[GEVariationEvent, ...]

    def __post_init__(self) -> None:
        if type(self.generation) is not int or self.generation < 0:
            raise ValueError("snapshot generation must be non-negative")
        if type(self.evaluations) is not int or self.evaluations < 0:
            raise ValueError("snapshot evaluations must be non-negative")
        if not self.population:
            raise ValueError("snapshot population must not be empty")
        object.__setattr__(self, "rng_state", _freeze(self.rng_state))


@dataclass(frozen=True)
class GESearchResult:
    population: tuple[Individual, ...]
    generations: int
    evaluations: int
    seed: int
    variation_events: tuple[GEVariationEvent, ...] = ()

    @property
    def best(self) -> Individual:
        return self.population[0]

    @property
    def middle(self) -> Individual:
        return self.population[len(self.population) // 2]

    @property
    def worst(self) -> Individual:
        return self.population[-1]


def _freeze(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_freeze(item) for item in value)
    if isinstance(value, tuple):
        return tuple(_freeze(item) for item in value)
    return value
