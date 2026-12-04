"""Minimal complete GE loop over an injected scientific evaluator."""

import math
from collections.abc import Callable

import numpy as np

from mohh.grammar import Grammar, fingerprint_grammar, map_genome
from mohh.search.ge.core import Individual, initialize, replace, tournament
from mohh.search.ge.models import (
    GEGenerationSnapshot,
    GESearchConfig,
    GESearchResult,
    GEVariationEvent,
)
from mohh.search.ge.variation import make_children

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
    _validate_seed(seed)
    rng = np.random.default_rng(seed)
    population = initialize(
        grammar,
        size=config.population_size,
        genome_length=config.genome_length,
        rng=rng,
        codon_values=config.codon_values,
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
    _validate_seed(seed)
    if snapshot.generation >= config.generations:
        raise ValueError("snapshot generation must precede the configured budget")
    if snapshot.seed is not None and snapshot.seed != seed:
        raise ValueError("snapshot seed does not match the requested experiment")
    if (
        snapshot.codon_values is not None
        and snapshot.codon_values != config.codon_values
    ):
        raise ValueError("snapshot codon values do not match the requested experiment")
    _validate_snapshot(grammar, snapshot, config)
    if snapshot.grammar_fingerprint != fingerprint_grammar(grammar):
        raise ValueError("snapshot grammar fingerprint does not match the request")
    if snapshot.search_config is None or _dynamics(snapshot.search_config) != _dynamics(
        config
    ):
        raise ValueError("snapshot search configuration does not match the request")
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


def _validate_snapshot(
    grammar: Grammar, snapshot: GEGenerationSnapshot, config: GESearchConfig
) -> None:
    """Check that a snapshot belongs to the configured GE state machine."""
    if len(snapshot.population) != config.population_size:
        raise ValueError(
            "snapshot population size must match the configured population"
        )
    if len(snapshot.variation_events) != snapshot.generation:
        raise ValueError("snapshot variation history is incomplete")
    if tuple(event.generation for event in snapshot.variation_events) != tuple(
        range(snapshot.generation)
    ):
        raise ValueError("snapshot variation history is not ordered")
    for individual in snapshot.population:
        if len(individual.genome) != config.genome_length:
            raise ValueError("snapshot genome length must match the configured genome")
        if individual.codon_values != config.codon_values:
            raise ValueError("snapshot individual codon values do not match the config")
        if individual.mapping.genome != individual.genome:
            raise ValueError("snapshot mapping does not match its genome")
        if individual.mapping != map_genome(grammar, individual.genome):
            raise ValueError("snapshot mapping does not match the configured grammar")
        if individual.fitness is None or not math.isfinite(individual.fitness):
            raise ValueError("snapshot population must contain finite fitness values")


def _validate_seed(seed: int) -> None:
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a non-negative integer")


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
    grammar_fingerprint = fingerprint_grammar(grammar)
    events = list(previous_events)
    for generation in range(start_generation, config.generations):
        parent_a = tournament(population, size=config.tournament_size, rng=rng)
        parent_b = tournament(population, size=config.tournament_size, rng=rng)
        parents = (parent_a, parent_b)
        children = make_children(
            grammar,
            parents,
            mutation_probability=config.mutation_probability,
            codon_values=config.codon_values,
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
                    seed,
                    config.codon_values,
                    config,
                    grammar_fingerprint,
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
        Individual(item.genome, item.mapping, float(value), item.codon_values)
        for item, value in zip(population, values, strict=True)
    )
    if any(
        item.fitness is None or not math.isfinite(item.fitness) for item in evaluated
    ):
        raise ValueError("evaluator must return finite fitness values")
    return evaluated, len(evaluated)


def _dynamics(config: GESearchConfig) -> tuple[int, int, int, float, int]:
    """Return evolution parameters; the generation budget may be extended."""
    return (
        config.population_size,
        config.genome_length,
        config.tournament_size,
        float(config.mutation_probability),
        config.codon_values,
    )
