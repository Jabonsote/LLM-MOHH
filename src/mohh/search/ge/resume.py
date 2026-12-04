"""Validation and restoration for resumable GE runs."""

import math

import numpy as np

from mohh.grammar import Grammar, fingerprint_grammar, map_genome
from mohh.search.ge.contracts import (
    Evaluator,
    GenerationObserver,
    RefreshableEvaluator,
)
from mohh.search.ge.core import Individual
from mohh.search.ge.models import GEGenerationSnapshot, GESearchConfig, GESearchResult
from mohh.search.ge.search import _continue_ge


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
    _restore_evaluator(evaluate, snapshot)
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
    if len(snapshot.population) != config.population_size:
        raise ValueError(
            "snapshot population size must match the configured population"
        )
    if len(snapshot.variation_events) != snapshot.generation:
        raise ValueError("snapshot variation history is incomplete")
    expected_generations = tuple(range(snapshot.generation))
    if (
        tuple(event.generation for event in snapshot.variation_events)
        != expected_generations
    ):
        raise ValueError("snapshot variation history is not ordered")
    for individual in snapshot.population:
        _validate_individual(grammar, individual, config)


def _validate_individual(
    grammar: Grammar, individual: Individual, config: GESearchConfig
) -> None:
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


def _restore_evaluator(evaluate: Evaluator, snapshot: GEGenerationSnapshot) -> None:
    restore = getattr(evaluate, "restore_state", None)
    if snapshot.evaluation_state is None:
        if callable(restore):
            raise ValueError("snapshot does not contain evaluator history")
        return
    if not callable(restore):
        raise ValueError("evaluator cannot restore the snapshot history")
    restore(snapshot.evaluation_state)
    if isinstance(evaluate, RefreshableEvaluator):
        ranking = getattr(evaluate, "ranking_snapshot", None)
        if ranking is None:
            actual = evaluate.refresh(snapshot.population)
            valid = actual == tuple(
                _snapshot_fitness(item.fitness) for item in snapshot.population
            )
        else:
            valid = all(
                ranking.fitness.get(item.candidate_id)
                == _snapshot_fitness(item.fitness)
                for item in snapshot.population
            )
        if not valid:
            raise ValueError("snapshot fitness does not match restored evaluator state")


def _snapshot_fitness(value: float | None) -> float:
    if value is None:
        raise ValueError("snapshot population must have evaluated fitness")
    return float(value)


def _validate_seed(seed: int) -> None:
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a non-negative integer")


def _dynamics(config: GESearchConfig) -> tuple[int | float, ...]:
    return (
        config.population_size,
        config.genome_length,
        config.tournament_size,
        config.offspring_size,
        float(config.crossover_probability),
        float(config.mutation_probability),
        config.codon_values,
    )
