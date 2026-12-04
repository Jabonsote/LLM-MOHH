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
    offspring_size: int = 2
    crossover_probability: float = 1.0
    mutation_probability: float = 0.05
    codon_values: int = 256

    def __post_init__(self) -> None:
        if (
            type(self.population_size) is not int
            or type(self.genome_length) is not int
            or self.population_size < 2
            or self.genome_length < 2
        ):
            raise ValueError("population and genome sizes must be at least two")
        if type(self.generations) is not int or self.generations < 1:
            raise ValueError("generations must be positive")
        if (
            type(self.offspring_size) is not int
            or not 1 <= self.offspring_size <= self.population_size
        ):
            raise ValueError("offspring size must fit the population")
        if type(self.codon_values) is not int or self.codon_values < 1:
            raise ValueError("codon values must be positive")
        if (
            isinstance(self.crossover_probability, bool)
            or not isinstance(self.crossover_probability, (int, float))
            or not math.isfinite(self.crossover_probability)
            or not 0.0 <= self.crossover_probability <= 1.0
        ):
            raise ValueError("crossover probability must be between zero and one")
        if (
            type(self.tournament_size) is not int
            or not 1 <= self.tournament_size <= self.population_size
        ):
            raise ValueError("tournament size must fit the population")
        if (
            isinstance(self.mutation_probability, bool)
            or not isinstance(self.mutation_probability, (int, float))
            or not math.isfinite(self.mutation_probability)
            or not 0.0 <= self.mutation_probability <= 1.0
        ):
            raise ValueError("mutation probability must be between zero and one")


@dataclass(frozen=True)
class GEVariationEvent:
    generation: int
    parent_genomes: tuple[tuple[int, ...], ...]
    child_genomes: tuple[tuple[int, ...], ...]

    def __post_init__(self) -> None:
        if type(self.generation) is not int or self.generation < 0:
            raise ValueError("variation generation must be non-negative")
        if not self.parent_genomes or not self.child_genomes:
            raise ValueError("variation event genomes must not be empty")
        if any(not genome for genome in (*self.parent_genomes, *self.child_genomes)):
            raise ValueError("variation event genomes must not be empty")


@dataclass(frozen=True)
class GEGenerationSnapshot:
    """Boundary snapshot; evaluations count candidate entries sent to evaluator."""

    generation: int
    population: tuple[Individual, ...]
    evaluations: int
    rng_state: Mapping[str, object]
    variation_events: tuple[GEVariationEvent, ...]
    seed: int | None = None
    codon_values: int | None = None
    search_config: GESearchConfig | None = None
    grammar_fingerprint: str | None = None
    evaluation_state: Mapping[str, object] | None = None

    def __post_init__(self) -> None:
        _validate_snapshot_metadata(self)
        _validate_snapshot_population(self.population)
        if len(self.variation_events) != self.generation:
            raise ValueError("snapshot variation history is incomplete")
        if tuple(event.generation for event in self.variation_events) != tuple(
            range(self.generation)
        ):
            raise ValueError("snapshot variation history is not ordered")
        object.__setattr__(self, "rng_state", _freeze(self.rng_state))
        if self.evaluation_state is not None:
            if not isinstance(self.evaluation_state, Mapping):
                raise ValueError("snapshot evaluator state must be a mapping")
            object.__setattr__(self, "evaluation_state", _freeze(self.evaluation_state))


def _validate_snapshot_metadata(snapshot: GEGenerationSnapshot) -> None:
    if type(snapshot.generation) is not int or snapshot.generation < 0:
        raise ValueError("snapshot generation must be non-negative")
    if type(snapshot.evaluations) is not int or snapshot.evaluations < 0:
        raise ValueError("snapshot evaluations must be non-negative")
    if not snapshot.population or any(
        not isinstance(item, Individual) for item in snapshot.population
    ):
        raise ValueError("snapshot population must contain individuals")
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
    if snapshot.grammar_fingerprint is not None and (
        not isinstance(snapshot.grammar_fingerprint, str)
        or len(snapshot.grammar_fingerprint) != 64
        or any(char not in "0123456789abcdef" for char in snapshot.grammar_fingerprint)
    ):
        raise ValueError("snapshot grammar fingerprint is invalid")
    if snapshot.search_config is not None and snapshot.generation > (
        snapshot.search_config.generations
    ):
        raise ValueError("snapshot generation exceeds its original budget")


def _validate_snapshot_population(population: tuple[Individual, ...]) -> None:
    if any(
        item.fitness is None
        or not math.isfinite(item.fitness)
        or item.mapping.genome != item.genome
        for item in population
    ):
        raise ValueError("snapshot population must be evaluated and consistent")


@dataclass(frozen=True)
class GESearchResult:
    """Search output; evaluations count all candidate entries sent to evaluator."""

    population: tuple[Individual, ...]
    generations: int
    evaluations: int
    seed: int
    variation_events: tuple[GEVariationEvent, ...] = ()
    objective_evaluations: int | None = None

    @property
    def candidate_evaluations(self) -> int:
        """Candidate entries submitted to the evaluator across all cohorts."""
        return self.evaluations

    def __post_init__(self) -> None:
        if not self.population or any(
            not isinstance(item, Individual) for item in self.population
        ):
            raise ValueError("GE result population must contain individuals")
        if any(
            item.fitness is None
            or not math.isfinite(item.fitness)
            or item.mapping.genome != item.genome
            for item in self.population
        ):
            raise ValueError("GE result population must be evaluated and consistent")
        if type(self.generations) is not int or self.generations < 0:
            raise ValueError("GE result generations must be non-negative")
        if type(self.evaluations) is not int or self.evaluations < 0:
            raise ValueError("GE result evaluations must be non-negative")
        if self.objective_evaluations is not None and (
            type(self.objective_evaluations) is not int
            or self.objective_evaluations < 0
        ):
            raise ValueError("GE objective evaluations must be non-negative or unknown")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("GE result seed must be a non-negative integer")
        if len(self.variation_events) != self.generations:
            raise ValueError("GE result variation history is incomplete")
        if tuple(event.generation for event in self.variation_events) != tuple(
            range(self.generations)
        ):
            raise ValueError("GE result variation history is not ordered")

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
