"""Reproducible dynamic grammar sampling tests."""

from mohh.characterization.sampling import sample_genomes
from mohh.grammar import parse_bnf


def test_sampling_is_reproducible_and_reports_failures():
    grammar = parse_bnf("<start> ::= cx | <start>")
    first, first_summary = sample_genomes(
        grammar, samples=20, genome_length=2, seed=7, max_wraps=0
    )
    second, second_summary = sample_genomes(
        grammar, samples=20, genome_length=2, seed=7, max_wraps=0
    )
    assert [item.genome for item in first] == [item.genome for item in second]
    assert first_summary == second_summary
    assert first_summary.attempts == 20
    assert first_summary.invalid == sum(first_summary.failure_counts.values())


def test_sampling_rejects_empty_profiles():
    grammar = parse_bnf("<start> ::= cx")
    try:
        sample_genomes(grammar, samples=0, genome_length=2, seed=1)
    except ValueError as error:
        assert "positive" in str(error)
    else:
        raise AssertionError("empty sampling profile must be rejected")
