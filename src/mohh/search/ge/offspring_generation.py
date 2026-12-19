"""Generate a complete generation while discarding invalid mappings."""

from collections.abc import Callable

import numpy as np

from mohh.grammar import Grammar
from mohh.grammar.observability import MappingEvent
from mohh.search.ge.configuration import GESearchConfig
from mohh.search.ge.core import Individual, tournament_pair
from mohh.search.ge.variation import make_children


class OffspringGenerationError(RuntimeError):
    """Explain why bounded GE resampling could not fill a generation."""

    def __init__(
        self,
        *,
        generation: int,
        expected: int,
        produced: int,
        attempts: int,
        invalid_mappings: int,
        invalid_candidates: int,
        parent_duplicates: int,
    ) -> None:
        self.generation = generation
        self.expected = expected
        self.produced = produced
        self.attempts = attempts
        self.invalid_mappings = invalid_mappings
        self.invalid_candidates = invalid_candidates
        self.parent_duplicates = parent_duplicates
        super().__init__(
            f"GE generation {generation} produced {produced} of {expected} "
            f"offspring after {attempts} attempts "
            f"(invalid mappings: {invalid_mappings}, "
            f"invalid candidates: {invalid_candidates}, "
            f"parent duplicates: {parent_duplicates})"
        )


def generate_offspring(
    grammar: Grammar,
    population: tuple[Individual, ...],
    config: GESearchConfig,
    generation: int,
    rng: np.random.Generator,
    candidate_validator: Callable[[tuple[str, ...] | None], bool] | None = None,
    mapping_observer: Callable[[MappingEvent], None] | None = None,
) -> tuple[tuple[Individual, ...], tuple[Individual, ...]]:
    """Resample invalid children until the configured offspring count is met."""
    parents: list[Individual] = []
    children: list[Individual] = []
    seen_phenotypes = {
        item.mapping.phenotype
        for item in population
        if not item.mapping.invalid and item.mapping.phenotype is not None
    }
    max_attempts = config.offspring_size * config.rejection_attempt_factor
    attempts = 0
    invalid_mappings = 0
    invalid_candidates = 0
    parent_duplicates = 0
    while len(children) < config.offspring_size and attempts < max_attempts:
        attempts += 1
        pair = tournament_pair(
            population,
            size=config.tournament_size,
            rng=rng,
            variation_profile=config.variation_profile,
        )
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
            variation_profile=config.variation_profile,
            mapping_observer=mapping_observer,
        )
        accepted = []
        for child in siblings:
            if child.mapping.invalid:
                invalid_mappings += 1
                continue
            if candidate_validator is not None and not candidate_validator(
                child.mapping.phenotype
            ):
                invalid_candidates += 1
                continue
            if (
                config.reject_duplicate_phenotypes
                and child.mapping.phenotype in seen_phenotypes
            ):
                parent_duplicates += 1
                continue
            accepted.append(child)
            if (
                config.reject_duplicate_phenotypes
                and child.mapping.phenotype is not None
            ):
                seen_phenotypes.add(child.mapping.phenotype)
        if accepted:
            parents.extend(pair)
            children.extend(
                _identify_children(tuple(accepted), generation, len(children))
            )
    if len(children) != config.offspring_size:
        raise OffspringGenerationError(
            generation=generation,
            expected=config.offspring_size,
            produced=len(children),
            attempts=attempts,
            invalid_mappings=invalid_mappings,
            invalid_candidates=invalid_candidates,
            parent_duplicates=parent_duplicates,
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
