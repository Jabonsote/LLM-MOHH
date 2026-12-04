"""Result and lifecycle helpers for deterministic grammar mapping."""

from collections.abc import Callable
from dataclasses import dataclass

from mohh.grammar.observability import MappingEvent


@dataclass(frozen=True)
class MappingResult:
    phenotype: tuple[str, ...] | None
    genome: tuple[int, ...]
    used_codons: int
    codon_cursor: int
    unique_codon_positions_used: tuple[int, ...]
    expansions: int
    nodes: int
    wraps: int
    depth: int
    invalid: bool
    failure_reason: str | None = None

    def __post_init__(self) -> None:
        _validate_counters(self)
        _validate_used_positions(self)
        _validate_codon_accounting(self)
        _validate_mapping_status(self)

    @property
    def unused_codon_positions(self) -> tuple[int, ...]:
        used = set(self.unique_codon_positions_used)
        return tuple(index for index in range(len(self.genome)) if index not in used)


def _validate_counters(result: MappingResult) -> None:
    counters = (
        result.used_codons,
        result.codon_cursor,
        result.expansions,
        result.nodes,
        result.wraps,
        result.depth,
    )
    if any(type(value) is not int or value < 0 for value in counters):
        raise ValueError("mapping counters must be non-negative integers")
    if result.codon_cursor > len(result.genome):
        raise ValueError("codon cursor exceeds genome length")


def _validate_used_positions(result: MappingResult) -> None:
    positions = result.unique_codon_positions_used
    if tuple(sorted(set(positions))) != positions or any(
        type(index) is not int or index < 0 or index >= len(result.genome)
        for index in positions
    ):
        raise ValueError("used codon positions are invalid")


def _validate_codon_accounting(result: MappingResult) -> None:
    if (
        len(result.unique_codon_positions_used) > result.used_codons
        or result.used_codons > result.expansions
    ):
        raise ValueError("mapping codon counters are inconsistent")


def _validate_mapping_status(result: MappingResult) -> None:
    if type(result.invalid) is not bool:
        raise ValueError("mapping invalid flag must be boolean")
    if result.invalid and not result.failure_reason:
        raise ValueError("invalid mappings require a failure reason")
    if not result.invalid and result.phenotype is None:
        raise ValueError("valid mappings require a phenotype")
    if not result.invalid and result.failure_reason is not None:
        raise ValueError("valid mappings cannot have a failure reason")


Observer = Callable[[MappingEvent], None] | None


def failure(
    genome: tuple[int, ...],
    consumed: int,
    cursor: int,
    used: set[int],
    expansions: int,
    nodes: int,
    wraps: int,
    depth: int,
    reason: str,
    observer: Observer,
) -> MappingResult:
    result = MappingResult(
        None,
        genome,
        consumed,
        cursor,
        tuple(sorted(used)),
        expansions,
        nodes,
        wraps,
        depth,
        True,
        reason,
    )
    return failed(observer, result)


def failed(observer: Observer, result: MappingResult) -> MappingResult:
    emit(
        observer,
        MappingEvent("mapping_failed", result.expansions, reason=result.failure_reason),
    )
    return result


def emit(observer: Observer, event: MappingEvent) -> None:
    if observer is not None:
        observer(event)
