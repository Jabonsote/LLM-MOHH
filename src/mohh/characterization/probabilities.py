"""Probability metrics for grammar alternatives under codon modulo mapping."""

import numpy as np
from numpy.typing import NDArray

from mohh.characterization._modulo_probabilities import (
    AlternativeProbabilities,
    modulo_probabilities,
    validate_codon_values,
)
from mohh.characterization._termination_analysis import (
    TerminationAnalysis,
    termination_probabilities,
)
from mohh.grammar.parser import Grammar
from mohh.grammar.validation import validate_grammar

__all__ = [
    "AlternativeProbabilities",
    "TerminationAnalysis",
    "reproduction_matrix",
    "spectral_radius",
    "modulo_probabilities",
    "termination_probabilities",
]


def reproduction_matrix(
    grammar: Grammar, *, codon_values: int = 256
) -> tuple[tuple[str, ...], NDArray[np.float64]]:
    """Build expected counts under independent uniform modulo codon choices."""
    validate_codon_values(codon_values)
    validate_grammar(grammar)
    symbols = tuple(grammar.productions)
    positions = {symbol: index for index, symbol in enumerate(symbols)}
    matrix = np.zeros((len(symbols), len(symbols)), dtype=np.float64)
    for row, symbol in enumerate(symbols):
        choices = grammar.productions[symbol]
        if not choices:
            continue
        probabilities = modulo_probabilities(
            len(choices), codon_values=codon_values
        ).probabilities
        for probability, choice in zip(probabilities, choices):
            for token in choice:
                if token.startswith("<") and token.endswith(">"):
                    target = token[1:-1]
                    matrix[row, positions[target]] += probability
    return symbols, matrix


def spectral_radius(matrix: NDArray[np.float64]) -> float:
    """Return the largest eigenvalue magnitude of a square matrix."""
    values = np.asarray(matrix, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] != values.shape[1]:
        raise ValueError("matrix must be square")
    if not np.isfinite(values).all():
        raise ValueError("matrix must be finite")
    return float(np.max(np.abs(np.linalg.eigvals(values)))) if values.size else 0.0
