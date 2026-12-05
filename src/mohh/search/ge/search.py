"""Minimal complete GE loop over an injected scientific evaluator."""

import math
from collections.abc import Callable, Mapping

import numpy as np

from mohh.grammar import Grammar, fingerprint_grammar
from mohh.search.ge.contracts import Evaluator, GenerationObserver
from mohh.search.ge.core import Individual, initialize, replace
from mohh.search.ge.models import (
    GEGenerationSnapshot,
    GESearchConfig,
    GESearchResult,
    GEVariationEvent,
)
from mohh.search.ge.offspring_generation import generate_offspring


def run_ge(
    grammar: Grammar,
    config: GESearchConfig,
    *,
    seed: int,
    evaluate: Evaluator,
    on_generation: GenerationObserver | None = None,
    candidate_validator: Callable[[tuple[str, ...] | None], bool] | None = None,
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
        rejection_attempt_factor=config.rejection_attempt_factor,
        reject_duplicate_phenotypes=config.reject_duplicate_phenotypes,
        candidate_validator=candidate_validator,
    )
    population, evaluations = _evaluate(population, evaluate)
    if on_generation is not None:
        on_generation(
            _generation_snapshot(
                generation=0,
                population=population,
                evaluations=evaluations,
                rng=rng,
                events=(),
                seed=seed,
                config=config,
                grammar_fingerprint=fingerprint_grammar(grammar),
                evaluate=evaluate,
            )
        )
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
        candidate_validator,
    )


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
    candidate_validator: Callable[[tuple[str, ...] | None], bool] | None,
) -> GESearchResult:
    grammar_fingerprint = fingerprint_grammar(grammar)
    events = list(previous_events)
    for generation in range(start_generation, config.generations):
        parents, children = generate_offspring(
            grammar, population, config, generation, rng, candidate_validator
        )
        events.append(
            GEVariationEvent(
                generation,
                tuple(parent.genome for parent in parents),
                tuple(child.genome for child in children),
            )
        )
        evaluated_cohort, evaluated_count = _evaluate(
            (*population, *children), evaluate
        )
        evaluated_parents = evaluated_cohort[: len(population)]
        evaluated_children = evaluated_cohort[len(population) :]
        population = replace(evaluated_parents, evaluated_children)
        evaluations += evaluated_count
        if on_generation is not None:
            on_generation(
                _generation_snapshot(
                    generation=generation + 1,
                    population=population,
                    evaluations=evaluations,
                    rng=rng,
                    events=tuple(events),
                    seed=seed,
                    config=config,
                    grammar_fingerprint=grammar_fingerprint,
                    evaluate=evaluate,
                )
            )
    return GESearchResult(
        population,
        config.generations,
        evaluations,
        seed,
        tuple(events),
        _objective_evaluations(evaluate),
    )


def _evaluate(
    population: tuple[Individual, ...], evaluate: Evaluator
) -> tuple[tuple[Individual, ...], int]:
    values = evaluate(population)
    if len(values) != len(population):
        raise ValueError("evaluator must return one fitness per individual")
    evaluated = tuple(
        Individual(
            item.genome,
            item.mapping,
            float(value),
            item.codon_values,
            item.candidate_id,
        )
        for item, value in zip(population, values, strict=True)
    )
    if any(
        item.fitness is None or not math.isfinite(item.fitness) for item in evaluated
    ):
        raise ValueError("evaluator must return finite fitness values")
    return evaluated, len(evaluated)


def _snapshot_evaluator(evaluate: Evaluator) -> Mapping[str, object] | None:
    snapshot = getattr(evaluate, "snapshot_state", None)
    return snapshot() if callable(snapshot) else None


def _generation_snapshot(
    *,
    generation: int,
    population: tuple[Individual, ...],
    evaluations: int,
    rng: np.random.Generator,
    events: tuple[GEVariationEvent, ...],
    seed: int,
    config: GESearchConfig,
    grammar_fingerprint: str,
    evaluate: Evaluator,
) -> GEGenerationSnapshot:
    return GEGenerationSnapshot(
        generation,
        population,
        evaluations,
        rng.bit_generator.state,
        events,
        seed,
        config.codon_values,
        config,
        grammar_fingerprint,
        _snapshot_evaluator(evaluate),
    )


def _objective_evaluations(evaluate: Evaluator) -> int | None:
    count = getattr(evaluate, "objective_evaluations", None)
    if count is None:
        return None
    if type(count) is not int or count < 0:
        raise ValueError("evaluator objective evaluations must be non-negative")
    return count
