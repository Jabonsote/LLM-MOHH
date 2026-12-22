"""Pure genotypic variation operators for the GE search state."""

import random
from collections.abc import Callable

import numpy as np

from mohh.grammar import Grammar
from mohh.grammar.observability import MappingEvent
from mohh.search.ge.configuration import (
    VARIATION_PROFILES,
    is_morales_profile,
    map_genome_for_profile,
)
from mohh.search.ge.core import Individual
from mohh.search.ge.morales_variation import k_point_crossover, uniform_mutation
from mohh.search.ge.operators import mutate_genome, one_point_crossover


def make_children(
    grammar: Grammar,
    parents: tuple[Individual, Individual],
    *,
    mutation_probability: float,
    crossover_probability: float = 1.0,
    codon_values: int = 256,
    generation: int = 1,
    offspring_index: int = 0,
    child_count: int = 2,
    rng: np.random.Generator,
    variation_profile: str = "modern",
    mapping_observer: Callable[[MappingEvent], None] | None = None,
) -> tuple[Individual, ...]:
    """Apply configured crossover and mutation, then map a sibling pair."""
    if (
        isinstance(crossover_probability, bool)
        or not isinstance(crossover_probability, (int, float))
        or not np.isfinite(crossover_probability)
        or not 0.0 <= crossover_probability <= 1.0
    ):
        raise ValueError("crossover probability must be between zero and one")
    if type(offspring_index) is not int or offspring_index < 0:
        raise ValueError("offspring index must be non-negative")
    if type(child_count) is not int or child_count not in (1, 2):
        raise ValueError("child count must be one or two")
    if (
        not isinstance(variation_profile, str)
        or variation_profile not in VARIATION_PROFILES
    ):
        raise ValueError("GE variation profile is unsupported")
    if is_morales_profile(variation_profile):
        genomes = _morales_operator_children(
            parents,
            crossover_probability,
            mutation_probability,
            codon_values,
            child_count,
            rng,
        )
        return _individuals(
            grammar,
            genomes,
            codon_values,
            generation,
            offspring_index,
            variation_profile,
            mapping_observer,
        )
    genomes = _cross(parents, crossover_probability, codon_values, rng)
    mutated = tuple(
        mutate_genome(
            genome,
            probability=mutation_probability,
            rng=rng,
            codon_values=codon_values,
        )
        for genome in genomes[:child_count]
    )
    return _individuals(
        grammar,
        mutated,
        codon_values,
        generation,
        offspring_index,
        variation_profile,
        mapping_observer,
    )


def _individuals(
    grammar: Grammar,
    genomes: tuple[tuple[int, ...], ...],
    codon_values: int,
    generation: int,
    offspring_index: int,
    variation_profile: str = "modern",
    mapping_observer: Callable[[MappingEvent], None] | None = None,
) -> tuple[Individual, ...]:
    return tuple(
        Individual(
            genome,
            map_genome_for_profile(
                grammar,
                genome,
                variation_profile=variation_profile,
                observer=mapping_observer,
                mapping_id=(
                    f"generation:{generation}:offspring:{offspring_index + offset}"
                ),
            ),
            codon_values=codon_values,
            candidate_id=(
                f"generation:{generation}:offspring:{offspring_index + offset}"
            ),
        )
        for offset, genome in enumerate(genomes)
    )


def _morales_operator_children(
    parents: tuple[Individual, Individual],
    crossover_probability: float,
    mutation_probability: float,
    codon_values: int,
    child_count: int,
    rng: np.random.Generator,
) -> tuple[tuple[int, ...], ...]:
    """Use reference operator formulas with explicitly seeded local streams."""
    if crossover_probability == 1.0 or (
        crossover_probability > 0.0 and rng.random() < crossover_probability
    ):
        crossover_seed = int(rng.integers(0, 2**32, dtype=np.uint64))
        genomes = k_point_crossover(
            parents[0].genome,
            parents[1].genome,
            (parents[0].mapping.used_codons, parents[1].mapping.used_codons),
            rng=random.Random(crossover_seed),
        )
    else:
        genomes = parents[0].genome, parents[1].genome
    mutated = tuple(
        uniform_mutation(
            genome,
            probability=mutation_probability,
            rng=rng,
            codon_max=codon_values - 1,
        )
        for genome in genomes
    )
    return mutated[:child_count]


def _cross(
    parents: tuple[Individual, Individual],
    probability: float,
    codon_values: int,
    rng: np.random.Generator,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    if probability == 1.0 or (probability > 0.0 and rng.random() < probability):
        return one_point_crossover(
            parents[0].genome,
            parents[1].genome,
            rng,
            codon_values=codon_values,
        )
    return parents[0].genome, parents[1].genome
