"""Small GE population operations with explicit state and RNG ownership."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from mohh.grammar import Grammar, MappingResult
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
    loop); the pool size stays capped at ``min(size, len(population))``
    so tiny populations cannot stall the redraw. Other profiles keep the
    historical exclude-first-from-pool selection.
    """
    first = tournament(population, size=size, rng=rng)
    if variation_profile == "morales-operator-distributions-v1":
        second = tournament(population, size=size, rng=rng)
        while second.candidate_id == first.candidate_id:
            second = tournament(population, size=size, rng=rng)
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
) -> tuple[Individual, ...]:
    """Survival: the best ``elite_size`` parents are kept unconditionally.

    The candidate pool is the protected elite plus the offspring, then it is
    truncated back to the parent population size.  Thus a configuration such
    as population=50, offspring=50, elite=15 evaluates a 100-candidate cohort
    but publishes exactly 50 survivors: the 15 protected parents and the 35
    best remaining candidates.  With ``elite_size=0`` this is the plain
    (mu+lambda) truncation.
    """
    if len(children) > len(parents):
        raise ValueError("children cannot exceed parent population size")
    if not 0 <= elite_size <= len(parents):
        raise ValueError("elite size must fit the parent population")
    ranked_parents = sorted(parents, key=_fitness_key)
    if elite_size:
        survivors = ranked_parents[:elite_size]
    else:
        survivors = ranked_parents[: len(parents) - len(children)]
    ranked = sorted((*survivors, *children), key=_fitness_key)
    return tuple(ranked[: len(parents)])


def _fitness_key(individual: Individual) -> float:
    if individual.fitness is None:
        raise ValueError("replacement requires evaluated individuals")
    return individual.fitness
