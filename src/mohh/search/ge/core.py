"""Small GE population operations with explicit state and RNG ownership."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from mohh.grammar import Grammar, MappingResult
from mohh.grammar.observability import MappingEvent
from mohh.search.ge._individual_fields import (
    resolved_candidate_id,
    validate_fitness,
    validate_genome,
    validate_mapping,
)
from mohh.search.ge._population_sampling import sample_initial_mappings


@dataclass(frozen=True)
class Individual:
    genome: tuple[int, ...]
    mapping: MappingResult
    fitness: float | None = None
    codon_values: int = 256
    candidate_id: str = ""

    def __post_init__(self) -> None:
        validate_genome(self.genome, self.codon_values)
        validate_mapping(self.genome, self.mapping)
        validate_fitness(self.fitness)
        candidate_id = resolved_candidate_id(self.genome, self.candidate_id)
        if candidate_id != self.candidate_id:
            object.__setattr__(self, "candidate_id", candidate_id)


def initialize(
    grammar: Grammar,
    *,
    size: int,
    genome_length: int,
    rng: np.random.Generator,
    codon_values: int = 256,
    rejection_attempt_factor: int = 30,
    reject_duplicate_phenotypes: bool = True,
    candidate_validator: Callable[[tuple[str, ...] | None], bool] | None = None,
    variation_profile: str = "modern",
    mapping_observer: Callable[[MappingEvent], None] | None = None,
) -> tuple[Individual, ...]:
    samples = sample_initial_mappings(
        grammar,
        size=size,
        genome_length=genome_length,
        rng=rng,
        codon_values=codon_values,
        rejection_attempt_factor=rejection_attempt_factor,
        reject_duplicate_phenotypes=reject_duplicate_phenotypes,
        candidate_validator=candidate_validator,
        variation_profile=variation_profile,
        mapping_observer=mapping_observer,
    )
    return tuple(
        Individual(
            genome,
            mapping,
            codon_values=codon_values,
            candidate_id=f"initial:{index}",
        )
        for index, (genome, mapping) in enumerate(samples)
    )


def tournament(
    population: tuple[Individual, ...], *, size: int, rng: np.random.Generator
) -> Individual:
    if not population or type(size) is not int or size < 1:
        raise ValueError("invalid tournament population or size")
    size = min(size, len(population))
    indexes = rng.choice(len(population), size=size, replace=False)
    candidates = [population[int(index)] for index in indexes]
    if any(item.fitness is None for item in candidates):
        raise ValueError("tournament requires evaluated individuals")
    return min(candidates, key=_fitness_key)


def tournament_pair(
    population: tuple[Individual, ...],
    *,
    size: int,
    rng: np.random.Generator,
    variation_profile: str = "modern",
) -> tuple[Individual, Individual]:
    """Select two distinct parents using independent tournament samples.

    The Morales profile re-draws the full second tournament until its
    winner differs from the first parent (the pinned source's rejection
    loop). Degenerate tournaments and pathological repeated draws use a
    bounded fallback so smoke tests cannot hang. Other profiles keep the
    exclude-first-from-pool selection.
    """
    first = tournament(population, size=size, rng=rng)
    if len(population) < 2:
        raise ValueError("tournament_pair requires at least two individuals")
    if variation_profile == "morales-operator-distributions-v1":
        # Scientific runs use size=3 with population=50, so this is the
        # original Morales redraw. The guard only covers degenerate smoke
        # configurations or a pathological tie/rejection stream.
        if size < len(population):
            for _ in range(max(32, 8 * len(population))):
                second = tournament(population, size=size, rng=rng)
                if second.candidate_id != first.candidate_id:
                    return first, second
        remaining = tuple(
            item for item in population if item.candidate_id != first.candidate_id
        )
        second = tournament(remaining, size=min(size, len(remaining)), rng=rng)
        return first, second
    remaining = tuple(
        item for item in population if item.candidate_id != first.candidate_id
    )
    second = tournament(remaining, size=min(size, len(remaining)), rng=rng)
    return first, second


def replace(
    parents: tuple[Individual, ...],
    children: tuple[Individual, ...],
    *,
    elite_size: int = 0,
    survival_strategy: str | None = None,
) -> tuple[Individual, ...]:
    """Apply a configurable survival policy and return exactly ``mu`` parents.

    ``mu_plus_lambda`` ranks the complete parent-plus-offspring cohort and
    truncates it to ``mu``. ``lambda_only`` ranks offspring only and requires
    at least ``mu`` offspring. ``protected_elitism`` first protects the best
    ``elite_size`` parents, then ranks the protected parents plus offspring.
    An omitted strategy preserves the direct-call API: a positive elite size
    selects protected elitism.
    """
    if not 0 <= elite_size <= len(parents):
        raise ValueError("elite size must fit the parent population")
    selected_strategy = survival_strategy or (
        "protected_elitism" if elite_size else "mu_plus_lambda"
    )
    if selected_strategy not in {
        "mu_plus_lambda",
        "lambda_only",
        "protected_elitism",
    }:
        raise ValueError("unsupported GE survival strategy")
    if selected_strategy == "lambda_only" and len(children) < len(parents):
        raise ValueError("lambda_only requires at least mu children")
    if len(children) > len(parents) and selected_strategy != "lambda_only":
        raise ValueError("children cannot exceed the parent population")
    if selected_strategy == "protected_elitism":
        if elite_size == 0:
            raise ValueError("protected elitism requires a positive elite size")
        ranked_parents = sorted(parents, key=_fitness_key)
        candidate_pool = (*ranked_parents[:elite_size], *children)
    elif selected_strategy == "lambda_only":
        candidate_pool = children
    else:
        candidate_pool = (*parents, *children)
    ranked = sorted(candidate_pool, key=_fitness_key)
    return tuple(ranked[: len(parents)])


def _fitness_key(individual: Individual) -> float:
    if individual.fitness is None:
        raise ValueError("replacement requires evaluated individuals")
    return individual.fitness
