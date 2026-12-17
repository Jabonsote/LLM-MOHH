"""Bounded variation operators matching the pinned Morales GE source.

The reference is ``e68afe1fef6ea18b8fe6ad8d16d9a3bcb0e49bf1``:
``KPointCrossover.run`` fixes the first cut at 1, samples the second from
``range(2, max(genome_usage))``, and swaps that slice for even loop indices.
The source constructs only those two cuts regardless of ``k_points``.
The paper's uniform mutation draws a Bernoulli mask, adds an integer sampled
uniformly from ``[-5, 5]`` to selected codons, and clips to the configured
inclusive codon maximum.

This module makes the source's implicit global RNGs explicit. It reproduces
the paper's variation profile, not the complete GE trajectory or its RNG
consumption order.
"""

import random
from collections.abc import Sequence

import numpy as np


def k_point_crossover(
    first: Sequence[int],
    second: Sequence[int],
    active_lengths: Sequence[int],
    *,
    rng: random.Random,
    k_points: int = 2,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Cross equal-length genotypes using Morales' active-length cut rule.

    ``active_lengths`` corresponds to Morales' ``genome_usage`` argument.
    The pinned source only defines two cut positions; its observable loop
    makes ``k_points=1`` a no-op and ``k_points=2`` or ``3`` one segment swap.
    Values above three would index beyond that source's two-element cut list,
    so this bounded implementation rejects them with a clear error.
    """
    _validate_crossover_inputs(first, second, active_lengths, rng, k_points)
    max_active_length = max(active_lengths)
    if max_active_length <= 2:
        # No cut range exists (tiny smoke genomes): the pinned loop swaps
        # nothing, so children are plain parent copies -- never an error.
        return tuple(first), tuple(second)
    second_cut = rng.sample(range(2, max_active_length), k=1)[0]

    child_one = list(first)
    child_two = list(second)
    if k_points >= 2:
        child_one[1:second_cut] = second[1:second_cut]
        child_two[1:second_cut] = first[1:second_cut]
    return tuple(child_one), tuple(child_two)


def uniform_mutation(
    genome: Sequence[int],
    *,
    probability: float,
    rng: np.random.Generator,
    codon_max: int,
) -> tuple[int, ...]:
    """Apply Morales' uniform integer mutation and inclusive clipping.

    ``codon_max`` is the configured maximum codon value (255 in the pinned
    source), not the number of possible codon values.
    """
    _validate_mutation_inputs(genome, probability, rng, codon_max)
    values = np.asarray(genome, dtype=np.int64)
    mask = rng.random(size=len(values)) < probability
    perturbations = rng.integers(-5, 6, size=len(values))
    mutated = np.clip(values + mask * perturbations, 0, codon_max)
    return tuple(int(value) for value in mutated)


def bit_flip_mutation(
    genome: Sequence[int],
    *,
    probability: float,
    rng: np.random.Generator,
    codon_max: int,
) -> tuple[int, ...]:
    """Compatibility implementation for the pinned original code path."""
    _validate_mutation_inputs(genome, probability, rng, codon_max)
    values = np.asarray(genome, dtype=np.int64)
    mask = rng.random(size=len(values)) < probability
    perturbations = rng.integers(-5, 5, size=len(values))
    mutated = np.clip(values + mask * perturbations, 0, codon_max)
    return tuple(int(value) for value in mutated)


def _validate_crossover_inputs(
    first: Sequence[int],
    second: Sequence[int],
    active_lengths: Sequence[int],
    rng: random.Random,
    k_points: int,
) -> None:
    if len(first) != len(second):
        raise ValueError("parents must have equal genome lengths")
    if len(active_lengths) == 0 or any(
        isinstance(length, (bool, np.bool_))
        or not isinstance(length, (int, np.integer))
        or length < 0
        for length in active_lengths
    ):
        raise ValueError("active lengths must be non-negative integers")
    if not isinstance(rng, random.Random):
        raise TypeError("rng must be an explicit random.Random instance")
    if type(k_points) is not int or not 1 <= k_points <= 3:
        raise ValueError("pinned Morales cut behavior supports k_points from 1 to 3")


def _validate_mutation_inputs(
    genome: Sequence[int],
    probability: float,
    rng: np.random.Generator,
    codon_max: int,
) -> None:
    if (
        isinstance(probability, bool)
        or not isinstance(probability, (int, float))
        or not np.isfinite(probability)
        or not 0.0 <= probability <= 1.0
    ):
        raise ValueError("mutation probability must be between zero and one")
    if type(codon_max) is not int or codon_max < 0:
        raise ValueError("codon_max must be a non-negative integer")
    if not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be an explicit numpy.random.Generator instance")
    if any(
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, np.integer))
        or not 0 <= value <= codon_max
        for value in genome
    ):
        raise ValueError("genome codons must be integers inside the configured domain")
