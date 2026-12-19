"""Rejection sampling for the initial GE population."""

from collections.abc import Callable

import numpy as np

from mohh.grammar import Grammar, MappingResult
from mohh.grammar.observability import MappingEvent
from mohh.search.ge.configuration import map_genome_for_profile


def sample_initial_mappings(
    grammar: Grammar,
    *,
    size: int,
    genome_length: int,
    rng: np.random.Generator,
    codon_values: int,
    rejection_attempt_factor: int,
    reject_duplicate_phenotypes: bool,
    candidate_validator: Callable[[tuple[str, ...] | None], bool] | None,
    variation_profile: str = "modern",
    mapping_observer: Callable[[MappingEvent], None] | None = None,
) -> list[tuple[tuple[int, ...], MappingResult]]:
    """Collect valid genomes, rejecting duplicates and functional failures."""
    validate_dimensions(size, genome_length, codon_values)
    validate_sampling_policy(rejection_attempt_factor, reject_duplicate_phenotypes)
    accepted: list[tuple[tuple[int, ...], MappingResult]] = []
    phenotypes: set[tuple[str, ...]] = set()
    max_rejections = size * rejection_attempt_factor
    rejections = 0
    attempts = 0
    while len(accepted) < size:
        attempts += 1
        genome = tuple(
            int(value) for value in rng.integers(0, codon_values, genome_length)
        )
        mapping = map_genome_for_profile(
            grammar,
            genome,
            variation_profile=variation_profile,
            observer=mapping_observer,
            mapping_id=f"initial-attempt:{attempts}",
        )
        if _rejected(
            mapping, phenotypes, reject_duplicate_phenotypes, candidate_validator
        ):
            rejections += 1
            if rejections > max_rejections:
                raise RuntimeError(
                    f"GE initialization produced {len(accepted)} of {size} valid "
                    f"individuals after {rejections} rejected attempts"
                )
            continue
        if mapping.phenotype is not None:
            phenotypes.add(mapping.phenotype)
        accepted.append((genome, mapping))
    return accepted


def validate_dimensions(size: int, genome_length: int, codon_values: int) -> None:
    if any(
        type(value) is not int or value < 1
        for value in (size, genome_length, codon_values)
    ):
        raise ValueError("population, genome, and codon dimensions must be positive")


def validate_sampling_policy(attempt_factor: int, reject_duplicates: bool) -> None:
    if type(attempt_factor) is not int or attempt_factor < 1:
        raise ValueError("rejection attempt factor must be positive")
    if type(reject_duplicates) is not bool:
        raise ValueError("duplicate phenotype policy must be boolean")


def _rejected(
    mapping: MappingResult,
    phenotypes: set[tuple[str, ...]],
    reject_duplicate_phenotypes: bool,
    candidate_validator: Callable[[tuple[str, ...] | None], bool] | None,
) -> bool:
    duplicate = reject_duplicate_phenotypes and mapping.phenotype in phenotypes
    functionally_invalid = (
        not mapping.invalid
        and candidate_validator is not None
        and not candidate_validator(mapping.phenotype)
    )
    return mapping.invalid or duplicate or functionally_invalid
