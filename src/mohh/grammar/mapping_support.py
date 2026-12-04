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

    @property
    def unused_codon_positions(self) -> tuple[int, ...]:
        used = set(self.unique_codon_positions_used)
        return tuple(index for index in range(len(self.genome)) if index not in used)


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
