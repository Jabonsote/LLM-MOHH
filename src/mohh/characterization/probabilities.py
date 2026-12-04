"""Probability metrics for grammar alternatives under codon modulo mapping."""

from dataclasses import dataclass
from math import log2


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
    if alternatives < 1 or codon_values < 1:
        raise ValueError("alternatives and codon_values must be positive")
    counts = tuple(
        sum(value % alternatives == choice for value in range(codon_values))
        for choice in range(alternatives)
    )
    probabilities = tuple(count / codon_values for count in counts)
    entropy = -sum(
        probability * log2(probability) for probability in probabilities if probability
    )
    normalized = entropy / log2(alternatives) if alternatives > 1 else None
    return AlternativeProbabilities(
        alternatives, codon_values, counts, probabilities, entropy, normalized
    )
