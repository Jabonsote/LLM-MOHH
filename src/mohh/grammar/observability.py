"""Typed, passive mapper observation contract."""

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class MappingEvent:
    """One deterministic mapper lifecycle event."""

    kind: str
    step: int
    token: str | None = None
    codon: int | None = None
    choice_index: int | None = None
    pending: int = 0
    reason: str | None = None
    consumed: int = 0
    codon_cursor: int = 0
    wraps: int = 0
    depth: int = 0
    nodes: int = 0
    mapping_id: str | None = None
    grammar_id: str | None = None
    grammar_fingerprint: str | None = None
    genotype_id: str | None = None
    phenotype_id: str | None = None
    alternative_count: int | None = None
    production: tuple[str, ...] | None = None


class MappingObserver(Protocol):
    """Consumer of mapper events; it must not influence mapping decisions."""

    def __call__(self, event: MappingEvent) -> None: ...
