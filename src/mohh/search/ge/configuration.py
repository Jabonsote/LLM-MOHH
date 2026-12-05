"""Validated configuration for grammatical evolution search."""

import math
from dataclasses import dataclass

VARIATION_PROFILES = frozenset({"modern", "morales-operator-distributions-v1"})


@dataclass(frozen=True)
class GESearchConfig:
    population_size: int = 6
    genome_length: int = 16
    generations: int = 2
    tournament_size: int = 2
    offspring_size: int = 2
    crossover_probability: float = 1.0
    mutation_probability: float = 0.05
    codon_values: int = 256
    rejection_attempt_factor: int = 30
    reject_duplicate_phenotypes: bool = True
    variation_profile: str = "modern"

    def __post_init__(self) -> None:
        _validate_dimensions(self)
        _validate_probabilities(self)
        _validate_selection(self)


def _validate_dimensions(config: GESearchConfig) -> None:
    if (
        type(config.population_size) is not int
        or type(config.genome_length) is not int
        or config.population_size < 2
        or config.genome_length < 2
    ):
        raise ValueError("population and genome sizes must be at least two")
    if type(config.generations) is not int or config.generations < 1:
        raise ValueError("generations must be positive")
    if (
        type(config.offspring_size) is not int
        or not 1 <= config.offspring_size <= config.population_size
    ):
        raise ValueError("offspring size must fit the population")
    if type(config.codon_values) is not int or config.codon_values < 1:
        raise ValueError("codon values must be positive")
    if (
        type(config.rejection_attempt_factor) is not int
        or config.rejection_attempt_factor < 1
    ):
        raise ValueError("rejection attempt factor must be positive")
    if type(config.reject_duplicate_phenotypes) is not bool:
        raise ValueError("duplicate phenotype policy must be boolean")
    if (
        not isinstance(config.variation_profile, str)
        or config.variation_profile not in VARIATION_PROFILES
    ):
        raise ValueError("GE variation profile is unsupported")


def _validate_probabilities(config: GESearchConfig) -> None:
    for label, value in (
        ("crossover", config.crossover_probability),
        ("mutation", config.mutation_probability),
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or not 0.0 <= value <= 1.0
        ):
            raise ValueError(f"{label} probability must be between zero and one")


def _validate_selection(config: GESearchConfig) -> None:
    if (
        type(config.tournament_size) is not int
        or not 1 <= config.tournament_size <= config.population_size
    ):
        raise ValueError("tournament size must fit the population")
