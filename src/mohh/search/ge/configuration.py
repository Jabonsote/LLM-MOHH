"""Validated configuration for grammatical evolution search."""

import math
from collections.abc import Callable
from dataclasses import dataclass

from mohh.grammar import Grammar, MappingResult, map_genome, map_genome_morales
from mohh.grammar.observability import MappingEvent
from mohh.moea.profile import GE_GENERATIONS, GE_OFFSPRING_SIZE, GE_POPULATION_SIZE

VARIATION_PROFILES = frozenset({"modern", "morales-operator-distributions-v1"})
SURVIVAL_STRATEGIES = frozenset({"mu_plus_lambda", "lambda_only", "protected_elitism"})

MORALES_VARIATION_PROFILE = "morales-operator-distributions-v1"
# Morales production mapping limits: no wraps, depth 90 (see mapping_morales).
MORALES_MAX_WRAPS = 0
MORALES_MAX_DEPTH = 90


def is_morales_profile(variation_profile: str) -> bool:
    """Return whether a variation profile selects Morales-fidelity mapping."""
    return variation_profile == MORALES_VARIATION_PROFILE


def map_genome_for_profile(
    grammar: Grammar,
    genome: tuple[int, ...],
    *,
    variation_profile: str,
    observer: Callable[[MappingEvent], None] | None = None,
    mapping_id: str | None = None,
    grammar_id: str | None = None,
) -> MappingResult:
    """Map a genome with the mapper selected by the variation profile.

    The Morales profile uses the exact Morales mapper with
    ``max_wraps=0`` and ``max_depth=90``; any other profile keeps the
    bounded default mapper. This is the single wiring point for the
    profile-aware mapper so initialization, offspring mapping, and resume
    validation cannot drift apart.
    """
    if is_morales_profile(variation_profile):
        return map_genome_morales(
            grammar,
            genome,
            max_wraps=MORALES_MAX_WRAPS,
            max_depth=MORALES_MAX_DEPTH,
            observer=observer,
            mapping_id=mapping_id,
            grammar_id=grammar_id,
        )
    return map_genome(
        grammar,
        genome,
        observer=observer,
        mapping_id=mapping_id,
        grammar_id=grammar_id,
    )


@dataclass(frozen=True)
class GESearchConfig:
    population_size: int = GE_POPULATION_SIZE
    genome_length: int = 16
    generations: int = GE_GENERATIONS
    external_archive_size: int = 15
    tournament_size: int = 3
    offspring_size: int = GE_OFFSPRING_SIZE
    elite_size: int | None = None
    survival_strategy: str | None = None
    crossover_probability: float = 1.0
    # GE externo: probabilidad de mutar cada codón con mutación uniforme de Morales.
    mutation_probability: float = 0.01
    codon_values: int = 256
    rejection_attempt_factor: int = 30
    reject_duplicate_phenotypes: bool = True
    variation_profile: str = "morales-operator-distributions-v1"
    workers: int = 0

    def __post_init__(self) -> None:
        _validate_dimensions(self)
        _validate_probabilities(self)
        _validate_selection(self)

    def effective_elite_size(self) -> int:
        """Return the protected-parent count used during survival selection."""
        if self.elite_size is not None:
            return self.elite_size
        return 0

    def effective_survival_strategy(self) -> str:
        """Return the survival policy used by the evolutionary loop."""
        if self.survival_strategy is not None:
            return self.survival_strategy
        return "protected_elitism" if self.elite_size else "mu_plus_lambda"

    def effective_representative_size(self) -> int:
        """Return the population slice used for Best/Middle/Worst artifacts."""
        if self.elite_size is not None and self.elite_size > 0:
            return self.elite_size
        return self.population_size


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
    if type(config.offspring_size) is not int or config.offspring_size < 1:
        raise ValueError("offspring size must fit the population")
    if config.elite_size is not None and (
        type(config.elite_size) is not int
        or not 0 <= config.elite_size <= config.population_size
    ):
        raise ValueError("elite size must fit the population")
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
    if type(config.workers) is not int or config.workers < 0:
        raise ValueError("workers must be a non-negative integer")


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
    if type(config.tournament_size) is not int or config.tournament_size < 1:
        raise ValueError("tournament size must be a positive integer")
    if config.survival_strategy is not None and (
        config.survival_strategy not in SURVIVAL_STRATEGIES
    ):
        raise ValueError("GE survival strategy is unsupported")
    if config.effective_survival_strategy() == "lambda_only" and (
        config.offspring_size < config.population_size
    ):
        raise ValueError(
            "lambda_only requires offspring_size to be at least population_size"
        )
    if (
        type(config.external_archive_size) is not int
        or config.external_archive_size < 1
    ):
        raise ValueError("external archive size must be positive")
