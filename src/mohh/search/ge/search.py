"""Minimal complete GE loop over an injected scientific evaluator."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np

from mohh.grammar import Grammar
from mohh.search.ge.core import Individual, initialize, replace, tournament
from mohh.search.ge.variation import make_children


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


@dataclass(frozen=True)
class GESearchResult:
    population: tuple[Individual, ...]
    generations: int
    evaluations: int
    seed: int
    variation_events: tuple[GEVariationEvent, ...] = ()

    @property
    def best(self) -> Individual:
        """Return the lowest-fitness individual in the ordered population."""
        return self.population[0]

    @property
    def middle(self) -> Individual:
        """Return the middle individual using the population order."""
        return self.population[len(self.population) // 2]

    @property
    def worst(self) -> Individual:
        """Return the highest-fitness individual in the ordered population."""
        return self.population[-1]


Evaluator = Callable[[tuple[Individual, ...]], tuple[float, ...]]
GenerationObserver = Callable[[GEGenerationSnapshot], None]


def run_ge(
    grammar: Grammar,
    config: GESearchConfig,
    *,
    seed: int,
    evaluate: Evaluator,
    on_generation: GenerationObserver | None = None,
) -> GESearchResult:
    """Run GE using an injected evaluator and lower fitness as better."""
    rng = np.random.default_rng(seed)
    population = initialize(
        grammar,
        size=config.population_size,
        genome_length=config.genome_length,
        rng=rng,
    )
    population, evaluations = _evaluate(population, evaluate)
    return _continue_ge(
        grammar,
        config,
        population,
        evaluations,
        (),
        0,
        rng,
        evaluate,
        on_generation,
        seed,
    )


def resume_ge(
    grammar: Grammar,
    config: GESearchConfig,
    snapshot: GEGenerationSnapshot,
    *,
    seed: int,
    evaluate: Evaluator,
    on_generation: GenerationObserver | None = None,
) -> GESearchResult:
    """Resume GE from a validated generation snapshot."""
    if snapshot.generation >= config.generations:
        raise ValueError("snapshot generation must precede the configured budget")
    rng = np.random.default_rng(seed)
    rng.bit_generator.state = dict(snapshot.rng_state)
    return _continue_ge(
        grammar,
        config,
        snapshot.population,
        snapshot.evaluations,
        snapshot.variation_events,
        snapshot.generation,
        rng,
        evaluate,
        on_generation,
        seed,
    )


def _continue_ge(
    grammar: Grammar,
    config: GESearchConfig,
    population: tuple[Individual, ...],
    evaluations: int,
    previous_events: tuple[GEVariationEvent, ...],
    start_generation: int,
    rng: np.random.Generator,
    evaluate: Evaluator,
    on_generation: GenerationObserver | None,
    seed: int,
) -> GESearchResult:
    events = list(previous_events)
    for generation in range(start_generation, config.generations):
        parent_a = tournament(population, size=config.tournament_size, rng=rng)
        parent_b = tournament(population, size=config.tournament_size, rng=rng)
        parents = (parent_a, parent_b)
        children = make_children(
            grammar,
            parents,
            mutation_probability=config.mutation_probability,
            rng=rng,
        )
        events.append(
            GEVariationEvent(
                generation,
                tuple(parent.genome for parent in parents),
                tuple(child.genome for child in children),
            )
        )
        evaluated_children, count = _evaluate(children, evaluate)
        population = replace(population, evaluated_children)
        evaluations += count
        if on_generation is not None:
            on_generation(
                GEGenerationSnapshot(
                    generation + 1,
                    population,
                    evaluations,
                    rng.bit_generator.state,
                    tuple(events),
                )
            )
    return GESearchResult(
        population, config.generations, evaluations, seed, tuple(events)
    )


def _evaluate(
    population: tuple[Individual, ...], evaluate: Evaluator
) -> tuple[tuple[Individual, ...], int]:
    values = evaluate(population)
    if len(values) != len(population):
        raise ValueError("evaluator must return one fitness per individual")
    evaluated = tuple(
        Individual(item.genome, item.mapping, float(value))
        for item, value in zip(population, values, strict=True)
    )
    return evaluated, len(evaluated)
