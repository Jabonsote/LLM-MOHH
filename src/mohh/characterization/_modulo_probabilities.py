"""Exact codon-modulo choice distributions for grammar alternatives."""

from dataclasses import dataclass
from math import isfinite, log2


@dataclass(frozen=True)
class AlternativeProbabilities:
    alternatives: int
    codon_values: int
    counts: tuple[int, ...]
    probabilities: tuple[float, ...]
    entropy_bits: float
    normalized_entropy: float | None


def modulo_probabilities(
    alternatives: int, *, codon_values: int = 256
) -> AlternativeProbabilities:
    """Return the exact distribution induced by ``codon % alternatives``."""
    if isinstance(alternatives, bool) or not isinstance(alternatives, int):
        raise ValueError("alternatives must be an integer")
    validate_codon_values(codon_values)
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


def validate_codon_values(codon_values: int) -> None:
    """Require a positive integer codon alphabet size."""
    if isinstance(codon_values, bool) or not isinstance(codon_values, int):
        raise ValueError("codon_values must be an integer")
    if codon_values < 1:
        raise ValueError("codon_values must be positive")


def is_finite_number(value: object) -> bool:
    """Reject booleans and non-finite numeric values."""
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and isfinite(value)
    )
