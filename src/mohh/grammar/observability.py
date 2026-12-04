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


class MappingObserver(Protocol):
    """Consumer of mapper events; it must not influence mapping decisions."""

    def __call__(self, event: MappingEvent) -> None: ...
