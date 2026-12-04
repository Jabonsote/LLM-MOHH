"""Tests for neutral GE mutation measurements."""

import pytest

from mohh.characterization.neutrality import measure_neutrality
from mohh.grammar import parse_bnf


def test_neutrality_counts_valid_and_invalid_transitions():
    summary = measure_neutrality(
        parse_bnf("<start> ::= cx"),
        ((1, 2), (3, 4)),
        mutations_per_genome=2,
        seed=4,
    )
    assert summary.attempts == 4
    assert summary.valid_transitions == 4
    assert summary.invalid_transitions == 0
    assert summary.phenotype_neutral == 4
    assert summary.neutral_rate == 1.0


def test_neutrality_rejects_empty_mutation_budget():
    with pytest.raises(ValueError, match="positive"):
        measure_neutrality(
            parse_bnf("<start> ::= cx"), (), mutations_per_genome=0, seed=1
        )
    with pytest.raises(ValueError, match="positive"):
        measure_neutrality(
            parse_bnf("<start> ::= cx"), (), mutations_per_genome=1, seed=1
        )
