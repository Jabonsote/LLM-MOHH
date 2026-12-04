"""Immutable records produced by semantic operator characterization."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ParentPair:
    """One immutable pair of permutation parents."""

    first: tuple[int, ...]
    second: tuple[int, ...]


@dataclass(frozen=True)
class SemanticRecord:
    """Observation for one operator invocation and its two offspring."""

    operator: str
    pair_index: int
    repetition: int
    valid: tuple[bool, bool]
    clones: tuple[bool, bool]
    hamming_to_first: tuple[int, int]
    hamming_to_second: tuple[int, int]
    kendall_to_first: tuple[int, int]
    kendall_to_second: tuple[int, int]
    adjacency_to_first: tuple[int, int]
    adjacency_to_second: tuple[int, int]
    signature: str
    error: str | None


@dataclass(frozen=True)
class SemanticSummary:
    """Aggregated observations; it does not represent search fitness."""

    operator: str
    calls: int
    expected_offspring: int
    valid_offspring: int
    invalid_offspring: int
    unique_offspring: int
    clones: int
    mean_hamming_to_nearest_parent: float
    records: tuple[SemanticRecord, ...]
