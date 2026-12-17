"""Deterministic checks for variation in pinned Morales commit e68afe1f."""

import random

import numpy as np
import pytest

from mohh.search.ge.morales_variation import bit_flip_mutation, k_point_crossover


def test_crossover_uses_seeded_active_length_cut_and_preserves_tails():
    first = (10, 11, 12, 13, 14, 15)
    second = (20, 21, 22, 23, 24, 25)
    expected_cut = random.Random(7).sample(range(2, 5), k=1)[0]

    child_one, child_two = k_point_crossover(
        first, second, (4, 5), rng=random.Random(7), k_points=2
    )

    assert child_one == first[:1] + second[1:expected_cut] + first[expected_cut:]
    assert child_two == second[:1] + first[1:expected_cut] + second[expected_cut:]
    assert first == (10, 11, 12, 13, 14, 15)
    assert second == (20, 21, 22, 23, 24, 25)


@pytest.mark.parametrize("k_points", [1, 3])
def test_crossover_matches_pinned_k_points_loop_behavior(k_points: int):
    first = (0, 1, 2, 3, 4)
    second = (5, 6, 7, 8, 9)
    cut = random.Random(2).sample(range(2, 4), k=1)[0]
    result = k_point_crossover(
        first, second, (4,), rng=random.Random(2), k_points=k_points
    )

    if k_points == 1:
        assert result == (first, second)
    else:
        assert result == (
            first[:1] + second[1:cut] + first[cut:],
            second[:1] + first[1:cut] + second[cut:],
        )


def test_crossover_handles_single_possible_active_cut():
    result = k_point_crossover((0, 1, 2, 3), (4, 5, 6, 7), (3,), rng=random.Random(0))

    assert result == ((0, 5, 2, 3), (4, 1, 6, 7))


def test_crossover_accepts_numpy_genomes_and_active_lengths():
    result = k_point_crossover(
        np.asarray([0, 1, 2, 3]),
        np.asarray([4, 5, 6, 7]),
        np.asarray([3]),
        rng=random.Random(0),
    )

    assert result == ((0, 5, 2, 3), (4, 1, 6, 7))


def test_crossover_accepts_consumption_beyond_genome_length_after_wrapping():
    first = (0, 1, 2, 3)
    second = (4, 5, 6, 7)
    cut = random.Random(0).sample(range(2, 8), k=1)[0]

    children = k_point_crossover(first, second, (8,), rng=random.Random(0))

    assert children == (
        first[:1] + second[1:cut] + first[cut:],
        second[:1] + first[1:cut] + second[cut:],
    )


def test_crossover_rejects_unavailable_cut_and_unsupported_k_points():
    # Active length <= 2 has no cut range: parents are returned unchanged.
    assert k_point_crossover((1, 2, 3), (4, 5, 6), (2,), rng=random.Random(1)) == (
        (1, 2, 3),
        (4, 5, 6),
    )
    with pytest.raises(ValueError, match="k_points"):
        k_point_crossover(
            (1, 2, 3, 4),
            (5, 6, 7, 8),
            (3,),
            rng=random.Random(1),
            k_points=4,
        )


def test_crossover_validates_parent_and_active_length_dimensions():
    with pytest.raises(ValueError, match="equal genome lengths"):
        k_point_crossover((1, 2), (3,), (1,), rng=random.Random(1))
    with pytest.raises(ValueError, match="active lengths"):
        k_point_crossover((1, 2, 3), (4, 5, 6), (-1,), rng=random.Random(1))
    with pytest.raises(ValueError, match="active lengths"):
        k_point_crossover((1, 2, 3), (4, 5, 6), (), rng=random.Random(1))


def test_bit_flip_mutation_matches_mask_perturbation_and_inclusive_clip():
    genome = (1, 254, 254, 0)
    expected_rng = np.random.default_rng(0)
    mask = expected_rng.random(size=len(genome)) < 1.0
    deltas = expected_rng.integers(-5, 5, size=len(genome))
    expected = tuple(
        int(value) for value in np.clip(np.asarray(genome) + mask * deltas, 0, 255)
    )
    result = bit_flip_mutation(
        genome, probability=1.0, rng=np.random.default_rng(0), codon_max=255
    )

    assert result == expected
    assert result == (0, 255, 255, 4)


@pytest.mark.parametrize("probability", [0.0, 1.0])
def test_bit_flip_mutation_probability_boundaries(probability: float):
    rng = np.random.default_rng(12)
    genome = (0, 100, 255)

    result = bit_flip_mutation(genome, probability=probability, rng=rng, codon_max=255)

    if probability == 0.0:
        assert result == genome
    else:
        assert len(result) == len(genome)
        assert all(0 <= value <= 255 for value in result)


def test_bit_flip_mutation_supports_explicit_non_default_codon_domain():
    result = bit_flip_mutation(
        (0, 14, 15),
        probability=1.0,
        rng=np.random.default_rng(4),
        codon_max=15,
    )

    assert len(result) == 3
    assert all(0 <= value <= 15 for value in result)


def test_bit_flip_mutation_accepts_numpy_genome():
    result = bit_flip_mutation(
        np.asarray([1, 2, 3]),
        probability=0.0,
        rng=np.random.default_rng(0),
        codon_max=255,
    )

    assert result == (1, 2, 3)


@pytest.mark.parametrize("probability", [-0.1, 1.1, float("nan"), True])
def test_bit_flip_mutation_rejects_invalid_probability(probability: float):
    with pytest.raises(ValueError, match="probability"):
        bit_flip_mutation(
            (1,), probability=probability, rng=np.random.default_rng(0), codon_max=255
        )


def test_bit_flip_mutation_rejects_codons_outside_configured_domain():
    with pytest.raises(ValueError, match="configured domain"):
        bit_flip_mutation(
            (0, 16),
            probability=0.5,
            rng=np.random.default_rng(0),
            codon_max=15,
        )
