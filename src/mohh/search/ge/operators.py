"""Primitive genotypic operators for the GE search state."""

from collections.abc import Sequence

import numpy as np

__all__ = ["mutate_genome", "one_point_crossover"]


def one_point_crossover(
    first: Sequence[int],
    second: Sequence[int],
    rng: np.random.Generator,
    *,
    codon_values: int = 256,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Create two children using one shared cut and no parent mutation."""
    if len(first) != len(second) or len(first) < 2:
        raise ValueError("parents must have equal length of at least two")
    if not _valid_genome(first, codon_values) or not _valid_genome(
        second, codon_values
    ):
        raise ValueError("parents must contain byte codons")
    cut = int(rng.integers(1, len(first)))
    return (
        tuple(first[:cut]) + tuple(second[cut:]),
        tuple(second[:cut]) + tuple(first[cut:]),
    )


def mutate_genome(
    genome: Sequence[int],
    *,
    probability: float,
    rng: np.random.Generator,
    codon_values: int = 256,
) -> tuple[int, ...]:
    """Mutate codons independently with values in the configured byte range."""
    if (
        isinstance(probability, bool)
        or not isinstance(probability, (int, float))
        or not np.isfinite(probability)
        or not 0.0 <= probability <= 1.0
    ):
        raise ValueError("mutation probability must be between zero and one")
    if not _valid_genome(genome, codon_values):
        raise ValueError("genome must contain byte codons")
    if probability == 0.0:
        return tuple(genome)
    values = list(genome)
    for index in range(len(values)):
        if rng.random() < probability:
            values[index] = int(rng.integers(0, codon_values))
    return tuple(values)


def _valid_genome(genome: Sequence[int], codon_values: int) -> bool:
    return (
        type(codon_values) is int
        and codon_values > 0
        and all(type(value) is int and 0 <= value < codon_values for value in genome)
    )
