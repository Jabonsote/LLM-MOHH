"""Immutable contracts for GE configuration, events, snapshots and results."""

import math
from collections.abc import Mapping
from dataclasses import dataclass

from mohh.search.ge.configuration import GESearchConfig
from mohh.search.ge.core import Individual
from mohh.search.ge.representatives import elite_representative_indices
from mohh.search.ge.snapshot_validation import freeze, validate_snapshot

__all__ = [
    "GESearchConfig",
    "GEGenerationSnapshot",
    "GEVariationEvent",
    "GESearchResult",
]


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
        validate_snapshot(self)
        object.__setattr__(self, "rng_state", freeze(self.rng_state))
        if self.evaluation_state is not None:
            if not isinstance(self.evaluation_state, Mapping):
                raise ValueError("snapshot evaluator state must be a mapping")
            object.__setattr__(self, "evaluation_state", freeze(self.evaluation_state))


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
        """Return the median-ranked member of the full population."""
        return self.population[len(self.population) // 2]

    @property
    def worst(self) -> Individual:
        return self.population[-1]

    def elite_representatives(
        self, elite_size: int
    ) -> tuple[Individual, Individual, Individual]:
        """Select Best/Middle/Worst using the reference elite index rule."""
        indices = elite_representative_indices(len(self.population), elite_size)
        return (
            self.population[indices[0]],
            self.population[indices[1]],
            self.population[indices[2]],
        )
