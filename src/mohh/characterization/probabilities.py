"""Probability metrics for grammar alternatives under codon modulo mapping."""

from dataclasses import dataclass
from math import isfinite, log2

import numpy as np
from numpy.typing import NDArray

from mohh.grammar.parser import Grammar
from mohh.grammar.validation import validate_grammar


@dataclass(frozen=True)
class AlternativeProbabilities:
    alternatives: int
    codon_values: int
    counts: tuple[int, ...]
    probabilities: tuple[float, ...]
    entropy_bits: float
    normalized_entropy: float | None


@dataclass(frozen=True)
class TerminationAnalysis:
    symbols: tuple[str, ...]
    probabilities: tuple[float, ...]
    iterations: int
    tolerance: float
    converged: bool
    distribution_model: str = "uniform_codon_modulo"
    assumptions: tuple[str, ...] = (
        "production choices are independent",
        "finite-genome wrapping is not modeled",
    )


def reproduction_matrix(
    grammar: Grammar, *, codon_values: int = 256
) -> tuple[tuple[str, ...], NDArray[np.float64]]:
    """Build expected counts under independent uniform modulo codon choices."""
    _validate_codon_values(codon_values)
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


def termination_probabilities(
    grammar: Grammar,
    *,
    codon_values: int = 256,
    tolerance: float = 1e-12,
    max_iterations: int = 10_000,
) -> TerminationAnalysis:
    """Estimate branching-model termination probabilities from zero.

    This assumes independent production choices and does not model finite
    genomes, codon reuse, or wrapping in the operational mapper.
    """
    _validate_termination_arguments(codon_values, tolerance, max_iterations)
    validate_grammar(grammar)
    symbols = tuple(grammar.productions)
    previous: NDArray[np.float64] = np.zeros(len(symbols), dtype=np.float64)
    positions = {symbol: index for index, symbol in enumerate(symbols)}
    for iteration in range(1, max_iterations + 1):
        current = _termination_step(grammar, symbols, positions, previous, codon_values)
        if float(np.max(np.abs(current - previous), initial=0.0)) <= tolerance:
            return TerminationAnalysis(
                symbols, tuple(current), iteration, tolerance, True
            )
        previous = current
    return TerminationAnalysis(
        symbols, tuple(previous), max_iterations, tolerance, False
    )


def _validate_termination_arguments(
    codon_values: int, tolerance: float, max_iterations: int
) -> None:
    _validate_codon_values(codon_values)
    if (
        isinstance(tolerance, bool)
        or not isinstance(tolerance, (int, float))
        or not isfinite(tolerance)
        or tolerance <= 0
    ):
        raise ValueError("tolerance must be positive")
    if isinstance(max_iterations, bool) or not isinstance(max_iterations, int):
        raise ValueError("max_iterations must be an integer")
    if max_iterations < 1:
        raise ValueError("iterations must be positive")


def _termination_step(
    grammar: Grammar,
    symbols: tuple[str, ...],
    positions: dict[str, int],
    previous: NDArray[np.float64],
    codon_values: int,
) -> NDArray[np.float64]:
    current = np.zeros_like(previous)
    for row, symbol in enumerate(symbols):
        choices = grammar.productions[symbol]
        if not choices:
            continue
        probabilities = modulo_probabilities(
            len(choices), codon_values=codon_values
        ).probabilities
        for probability, choice in zip(probabilities, choices):
            value = _choice_termination_value(choice, positions, previous)
            current[row] += probability * value
    return current


def _choice_termination_value(
    choice: tuple[str, ...], positions: dict[str, int], previous: NDArray[np.float64]
) -> float:
    value = 1.0
    for token in choice:
        if token.startswith("<") and token.endswith(">"):
            target = positions.get(token[1:-1])
            value *= previous[target] if target is not None else 0.0
    return value


def modulo_probabilities(
    alternatives: int, *, codon_values: int = 256
) -> AlternativeProbabilities:
    """Return the exact distribution induced by ``codon % alternatives``."""
    if isinstance(alternatives, bool) or not isinstance(alternatives, int):
        raise ValueError("alternatives must be an integer")
    _validate_codon_values(codon_values)
    if alternatives < 1:
        raise ValueError("alternatives and codon_values must be positive")
    quotient, remainder = divmod(codon_values, alternatives)
    counts = tuple(quotient + (choice < remainder) for choice in range(alternatives))
    probabilities = tuple(count / codon_values for count in counts)
    entropy = -sum(
        probability * log2(probability) for probability in probabilities if probability
    )
    normalized = entropy / log2(alternatives) if alternatives > 1 else None
    return AlternativeProbabilities(
        alternatives, codon_values, counts, probabilities, entropy, normalized
    )


def _validate_codon_values(codon_values: int) -> None:
    if isinstance(codon_values, bool) or not isinstance(codon_values, int):
        raise ValueError("codon_values must be an integer")
    if codon_values < 1:
        raise ValueError("codon_values must be positive")
