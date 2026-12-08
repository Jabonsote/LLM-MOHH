"""Branching-model termination analysis for grammars."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from mohh.characterization._modulo_probabilities import (
    is_finite_number,
    modulo_probabilities,
    validate_codon_values,
)
from mohh.grammar.parser import Grammar
from mohh.grammar.validation import validate_grammar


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
    validate_codon_values(codon_values)
    if not is_finite_number(tolerance) or tolerance <= 0:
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
