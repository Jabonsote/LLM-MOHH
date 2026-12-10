"""Independent tests for modulo-selection probability metrics."""

import numpy as np
import pytest

from mohh.characterization.probabilities import (
    modulo_probabilities,
    reproduction_matrix,
    spectral_radius,
    termination_probabilities,
)
from mohh.grammar import parse_bnf


def test_modulo_probabilities_match_known_256_codon_counts():
    result = modulo_probabilities(3)
    assert result.counts == (86, 85, 85)
    assert sum(result.probabilities) == pytest.approx(1.0)
    assert result.normalized_entropy is not None


def test_single_alternative_has_zero_entropy_and_no_normalization():
    result = modulo_probabilities(1)
    assert result.counts == (256,)
    assert result.entropy_bits == 0
    assert result.normalized_entropy is None


def test_modulo_distribution_matches_exhaustive_small_domains():
    for codon_values in range(1, 9):
        for alternatives in range(1, 10):
            result = modulo_probabilities(alternatives, codon_values=codon_values)
            expected = tuple(
                sum(codon % alternatives == choice for codon in range(codon_values))
                for choice in range(alternatives)
            )
            assert result.counts == expected


def test_modulo_distribution_scales_to_32_bit_codon_domains():
    result = modulo_probabilities(5, codon_values=2**32)
    assert result.counts == (
        858_993_460,
        858_993_459,
        858_993_459,
        858_993_459,
        858_993_459,
    )
    assert sum(result.counts) == 2**32


def test_reproduction_matrix_and_radius_capture_recursive_growth():
    grammar = parse_bnf("<start> ::= <start> | x")
    symbols, matrix = reproduction_matrix(grammar, codon_values=4)
    assert symbols == ("start",)
    assert matrix[0, 0] == 0.5
    assert spectral_radius(matrix) == 0.5


def test_reproduction_matrix_counts_repeated_children():
    grammar = parse_bnf("<start> ::= <child><child>\n<child> ::= x")
    symbols, matrix = reproduction_matrix(grammar, codon_values=1)
    assert symbols == ("start", "child")
    assert matrix.tolist() == [[0.0, 2.0], [0.0, 0.0]]
    assert spectral_radius(matrix) == 0.0


def test_branching_analysis_rejects_undefined_references_consistently():
    grammar = parse_bnf("<start> ::= <missing>")
    for analyze in (reproduction_matrix, termination_probabilities):
        with pytest.raises(ValueError, match="undefined nonterminal"):
            analyze(grammar)


def test_termination_analysis_reports_independent_branching_assumptions():
    grammar = parse_bnf("<start> ::= <start><start> | x")
    result = termination_probabilities(grammar, codon_values=2, max_iterations=1)
    assert not result.converged
    assert result.distribution_model == "uniform_codon_modulo"
    assert "finite-genome wrapping is not modeled" in result.assumptions


def test_termination_probabilities_reach_one_for_productive_grammar():
    grammar = parse_bnf("<start> ::= <start> | x")
    result = termination_probabilities(grammar, codon_values=4)
    assert result.converged
    assert result.probabilities == pytest.approx((1.0,))


@pytest.mark.parametrize("value", [0, -1, 1.5, True])
def test_probability_metrics_reject_invalid_codon_domains(value):
    with pytest.raises(ValueError, match="codon_values"):
        modulo_probabilities(2, codon_values=value)


def test_termination_probabilities_reject_non_finite_tolerance():
    grammar = parse_bnf("<start> ::= x")
    with pytest.raises(ValueError, match="tolerance"):
        termination_probabilities(grammar, tolerance=float("nan"))


@pytest.mark.parametrize("value", [True, "1", 0])
def test_termination_probabilities_rejects_invalid_tolerance(value):
    grammar = parse_bnf("<start> ::= x")
    with pytest.raises(ValueError, match="tolerance"):
        termination_probabilities(grammar, tolerance=value)


@pytest.mark.parametrize("value", [True, "1", 0])
def test_termination_probabilities_rejects_invalid_iteration_budget(value):
    grammar = parse_bnf("<start> ::= x")
    with pytest.raises(ValueError):
        termination_probabilities(grammar, max_iterations=value)


def test_empty_productions_have_zero_reproduction_and_termination():
    grammar = parse_bnf("<start> ::= x")
    grammar = type(grammar)({"start": ()}, "start")
    symbols, matrix = reproduction_matrix(grammar)
    assert symbols == ("start",)
    assert matrix.tolist() == [[0.0]]
    result = termination_probabilities(grammar)
    assert result.probabilities == (0.0,)


def test_spectral_radius_rejects_non_finite_matrix():
    with pytest.raises(ValueError, match="finite"):
        spectral_radius(np.array([[float("nan")]]))
