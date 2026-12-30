"""Minimal complete GE loop over an injected scientific evaluator."""

from collections.abc import Callable

import numpy as np

from mohh.grammar import Grammar, fingerprint_grammar
from mohh.grammar.observability import MappingEvent
from mohh.search.ge.contracts import CohortObserver, Evaluator, GenerationObserver
from mohh.search.ge.core import Individual, initialize, replace
from mohh.search.ge.fitness import _evaluate, _objective_evaluations
from mohh.search.ge.generation_snapshot import _generation_snapshot
from mohh.search.ge.models import GESearchConfig, GESearchResult, GEVariationEvent
from mohh.search.ge.offspring_generation import generate_offspring


def _set_generation(evaluate: Evaluator, generation: int) -> None:
    setter = getattr(evaluate, "set_generation", None)
    if callable(setter):
        setter(generation)


def run_ge(
    grammar: Grammar,
    config: GESearchConfig,
    *,
    seed: int,
    evaluate: Evaluator,
    on_generation: GenerationObserver | None = None,
    on_cohort: CohortObserver | None = None,
    candidate_validator: Callable[[tuple[str, ...] | None], bool] | None = None,
    mapping_observer: Callable[[MappingEvent], None] | None = None,
) -> GESearchResult:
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
        variation_profile=config.variation_profile,
        mapping_observer=mapping_observer,
    )
    _set_generation(evaluate, 0)
    population, evaluations = _evaluate(population, evaluate)
    if on_cohort is not None:
        on_cohort(0, population)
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
        on_cohort,
        seed,
        candidate_validator,
        mapping_observer,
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
    on_cohort: CohortObserver | None,
    seed: int,
    candidate_validator: Callable[[tuple[str, ...] | None], bool] | None,
    mapping_observer: Callable[[MappingEvent], None] | None = None,
) -> GESearchResult:
    grammar_fingerprint = fingerprint_grammar(grammar)
    events = list(previous_events)
    for generation in range(start_generation, config.generations):
        _set_generation(evaluate, generation + 1)
        parents, children = generate_offspring(
            grammar,
            population,
            config,
            generation,
            rng,
            candidate_validator,
            mapping_observer,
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
        if on_cohort is not None:
            on_cohort(generation + 1, evaluated_cohort)
        population = replace(
            evaluated_parents,
            evaluated_children,
            elite_size=config.effective_elite_size(),
            survival_strategy=config.effective_survival_strategy(),
        )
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
