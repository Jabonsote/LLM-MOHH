"""Validation and restoration for resumable GE runs."""

import math
from collections.abc import Callable

from mohh.grammar import Grammar, fingerprint_grammar
from mohh.grammar.observability import MappingEvent
from mohh.search.ge.configuration import map_genome_for_profile
from mohh.search.ge.contracts import (
    CohortObserver,
    Evaluator,
    GenerationObserver,
)
from mohh.search.ge.core import Individual
from mohh.search.ge.models import GEGenerationSnapshot, GESearchConfig, GESearchResult
from mohh.search.ge.resume_validation import restore_evaluator, restore_rng
from mohh.search.ge.search import _continue_ge


def resume_ge(
    grammar: Grammar,
    config: GESearchConfig,
    snapshot: GEGenerationSnapshot,
    *,
    seed: int,
    evaluate: Evaluator,
    on_generation: GenerationObserver | None = None,
    on_cohort: CohortObserver | None = None,
    candidate_validator: Callable[[tuple[str, ...] | None], bool] | None = None,
    mapping_observer: Callable[[MappingEvent], None] | None = None,
) -> GESearchResult:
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
    if snapshot.search_config is None:
        raise ValueError("snapshot search configuration does not match the request")
    for field, label in (
        ("population_size", "population size"),
        ("genome_length", "genome length"),
    ):
        if getattr(snapshot.search_config, field) != getattr(config, field):
            raise ValueError(f"snapshot {label} does not match the request")
    if _dynamics(snapshot.search_config) != _dynamics(config):
        raise ValueError("snapshot search configuration does not match the request")
    _validate_snapshot(grammar, snapshot, config)
    if snapshot.grammar_fingerprint != fingerprint_grammar(grammar):
        raise ValueError("snapshot grammar fingerprint does not match the request")
    rng = restore_rng(seed, snapshot.rng_state)
    restore_evaluator(evaluate, snapshot)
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
        on_cohort,
        seed,
        candidate_validator,
        mapping_observer,
    )


def _validate_snapshot(
    grammar: Grammar, snapshot: GEGenerationSnapshot, config: GESearchConfig
) -> None:
    # Every generation boundary stores the published survivor population, not
    # the transient parent+offspring evaluation cohort.
    expected_size = config.population_size
    if len(snapshot.population) != expected_size:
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
    if individual.mapping != map_genome_for_profile(
        grammar, individual.genome, variation_profile=config.variation_profile
    ):
        raise ValueError("snapshot mapping does not match the configured grammar")
    if individual.fitness is None or not math.isfinite(individual.fitness):
        raise ValueError("snapshot population must contain finite fitness values")


def _validate_seed(seed: int) -> None:
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a non-negative integer")


def _dynamics(config: GESearchConfig) -> tuple[int | float | bool | str, ...]:
    return (
        config.population_size,
        config.genome_length,
        config.tournament_size,
        config.offspring_size,
        float(config.crossover_probability),
        float(config.mutation_probability),
        config.codon_values,
        config.rejection_attempt_factor,
        config.reject_duplicate_phenotypes,
        config.survival_strategy or "",
        config.variation_profile or "",
    )
