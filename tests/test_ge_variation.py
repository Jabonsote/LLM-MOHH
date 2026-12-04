"""Tests for reproducible GE genotypic variation."""

import numpy as np

from mohh.grammar import parse_bnf
from mohh.search.ge import initialize
from mohh.search.ge.variation import make_children, mutate_genome, one_point_crossover


def test_one_point_crossover_preserves_parents_and_is_reproducible():
    first = (1, 2, 3, 4)
    second = (5, 6, 7, 8)
    result = one_point_crossover(first, second, np.random.default_rng(2))
    repeated = one_point_crossover(first, second, np.random.default_rng(2))
    assert result == repeated
    assert first == (1, 2, 3, 4)
    assert second == (5, 6, 7, 8)


def test_mutation_probability_zero_is_identity():
    genome = (1, 2, 3)
    assert (
        mutate_genome(genome, probability=0.0, rng=np.random.default_rng(1)) == genome
    )


def test_mutation_rejects_non_finite_probability():
    with np.testing.assert_raises(ValueError):
        mutate_genome((1, 2), probability=float("nan"), rng=np.random.default_rng(1))


def test_mutation_supports_configured_codon_domain():
    result = mutate_genome(
        (1, 2, 3),
        probability=1.0,
        rng=np.random.default_rng(1),
        codon_values=16,
    )
    assert all(0 <= value < 16 for value in result)


def test_mutation_rejects_invalid_codon_domain():
    with np.testing.assert_raises(ValueError):
        mutate_genome(
            (1, 2), probability=0.0, rng=np.random.default_rng(1), codon_values=0
        )


def test_mutation_rejects_boolean_probability_and_invalid_codons():
    with np.testing.assert_raises(ValueError):
        mutate_genome((1, 2), probability=True, rng=np.random.default_rng(1))
    with np.testing.assert_raises(ValueError):
        mutate_genome((1, 256), probability=0.1, rng=np.random.default_rng(1))


def test_make_children_maps_real_genotypes():
    grammar = parse_bnf("<start> ::= cx | pmx | ox")
    parents = initialize(grammar, size=2, genome_length=4, rng=np.random.default_rng(3))
    children = make_children(
        grammar,
        (parents[0], parents[1]),
        mutation_probability=0.1,
        rng=np.random.default_rng(4),
    )
    assert len(children) == 2
    assert all(child.mapping.genome == child.genome for child in children)
