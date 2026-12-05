"""Generate a complete generation while discarding invalid mappings."""

from collections.abc import Callable

import numpy as np

from mohh.grammar import Grammar
from mohh.search.ge.configuration import GESearchConfig
from mohh.search.ge.core import Individual, tournament_pair
from mohh.search.ge.variation import make_children


def generate_offspring(
    grammar: Grammar,
    population: tuple[Individual, ...],
    config: GESearchConfig,
    generation: int,
    rng: np.random.Generator,
    candidate_validator: Callable[[tuple[str, ...] | None], bool] | None = None,
) -> tuple[tuple[Individual, ...], tuple[Individual, ...]]:
    """Resample invalid children until the configured offspring count is met."""
    parents: list[Individual] = []
    children: list[Individual] = []
    parent_phenotypes = {
        item.mapping.phenotype
        for item in population
        if not item.mapping.invalid and item.mapping.phenotype is not None
    }
    max_attempts = config.offspring_size * config.rejection_attempt_factor
    attempts = 0
    while len(children) < config.offspring_size and attempts < max_attempts:
        attempts += 1
        pair = tournament_pair(population, size=config.tournament_size, rng=rng)
        siblings = make_children(
            grammar,
            pair,
            mutation_probability=config.mutation_probability,
            crossover_probability=config.crossover_probability,
            codon_values=config.codon_values,
            generation=generation + 1,
            offspring_index=len(children),
            child_count=min(2, config.offspring_size - len(children)),
            rng=rng,
        )
        accepted = tuple(
            child
            for child in siblings
            if not child.mapping.invalid
            and (
                candidate_validator is None
                or candidate_validator(child.mapping.phenotype)
            )
            and (
                not config.reject_duplicate_phenotypes
                or child.mapping.phenotype not in parent_phenotypes
            )
        )
        if accepted:
            parents.extend(pair)
            children.extend(_identify_children(accepted, generation, len(children)))
    if len(children) != config.offspring_size:
        raise RuntimeError(
            f"GE generation produced {len(children)} of {config.offspring_size} "
            f"valid offspring after {max_attempts} attempts"
        )
    return tuple(parents), tuple(children)


def _identify_children(
    children: tuple[Individual, ...], generation: int, start_index: int
) -> tuple[Individual, ...]:
    return tuple(
        Individual(
            child.genome,
            child.mapping,
            codon_values=child.codon_values,
            candidate_id=(
                f"generation:{generation + 1}:offspring:{start_index + offset}"
            ),
        )
        for offset, child in enumerate(children)
    )
