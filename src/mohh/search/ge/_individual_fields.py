"""Field validation for GE individuals."""

import math
from hashlib import sha256

from mohh.grammar import MappingResult


def validate_genome(genome: object, codon_values: int) -> None:
    if not isinstance(genome, tuple) or not genome:
        raise ValueError("individual genome must be a nonempty tuple")
    if type(codon_values) is not int or codon_values < 1:
        raise ValueError("individual codon values must be positive")
    if any(type(value) is not int or not 0 <= value < codon_values for value in genome):
        raise ValueError("individual genome contains an out-of-domain codon")


def validate_mapping(genome: tuple[int, ...], mapping: object) -> None:
    if not isinstance(mapping, MappingResult):
        raise ValueError("individual mapping must be a MappingResult")
    if mapping.genome != genome:
        raise ValueError("individual genome and mapping must match")


def validate_fitness(fitness: float | None) -> None:
    if fitness is not None and (
        isinstance(fitness, bool)
        or not isinstance(fitness, (int, float))
        or not math.isfinite(float(fitness))
    ):
        raise ValueError("individual fitness must be finite")


def resolved_candidate_id(genome: tuple[int, ...], candidate_id: str) -> str:
    """Derive a content identity when none was supplied."""
    if candidate_id:
        if not isinstance(candidate_id, str) or not candidate_id.strip():
            raise ValueError("individual candidate ID must not be empty")
        return candidate_id
    identity = ",".join(map(str, genome)).encode("ascii")
    return f"genome:{sha256(identity).hexdigest()}"
