"""Immutable records produced by semantic operator characterization."""

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ParentPair:
    """One immutable pair of permutation parents."""

    first: tuple[int, ...]
    second: tuple[int, ...]

    def __post_init__(self) -> None:
        if not self.first or len(self.first) != len(self.second):
            raise ValueError("parent permutations must have equal nonzero length")
        if any(
            not isinstance(value, int) or isinstance(value, bool)
            for value in (*self.first, *self.second)
        ):
            raise ValueError("parent permutations must contain integers")
        if len(set(self.first)) != len(self.first) or len(set(self.second)) != len(
            self.second
        ):
            raise ValueError("parent permutations must not contain duplicates")
        if set(self.first) != set(self.second):
            raise ValueError("parent permutations must contain the same values")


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

    def __post_init__(self) -> None:
        if not isinstance(self.operator, str) or not self.operator:
            raise ValueError("semantic operator identity is required")
        if type(self.pair_index) is not int or self.pair_index < 0:
            raise ValueError("semantic pair index must be non-negative")
        if type(self.repetition) is not int or self.repetition < 0:
            raise ValueError("semantic repetition must be non-negative")
        flags = (self.valid, self.clones)
        distances = (
            self.hamming_to_first,
            self.hamming_to_second,
            self.kendall_to_first,
            self.kendall_to_second,
            self.adjacency_to_first,
            self.adjacency_to_second,
        )
        if any(not _pair(value, bool) for value in flags):
            raise ValueError("semantic flags must contain two booleans")
        if any(not _pair(value, int, nonnegative=True) for value in distances):
            raise ValueError(
                "semantic distances must contain two non-negative integers"
            )
        if not isinstance(self.signature, str):
            raise ValueError("semantic signature must be a string")
        if self.error is None and not self.signature:
            raise ValueError("successful semantic records require a signature")
        if self.error is not None and (
            not isinstance(self.error, str) or not self.error
        ):
            raise ValueError("semantic errors must be non-empty strings")


def _pair(value: object, item_type: type, *, nonnegative: bool = False) -> bool:
    return (
        isinstance(value, tuple)
        and len(value) == 2
        and all(_valid_item(item, item_type, nonnegative) for item in value)
    )


def _valid_item(item: Any, item_type: type, nonnegative: bool) -> bool:
    if type(item) is not item_type:
        return False
    return not nonnegative or (isinstance(item, int) and item >= 0)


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
