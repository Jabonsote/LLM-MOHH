"""Mutable codon accounting for the BNF mapper."""

from collections.abc import Callable
from dataclasses import dataclass, field

from mohh.grammar.mapping_support import MappingResult, failure
from mohh.grammar.observability import MappingEvent


@dataclass
class MappingState:
    cursor: int = 0
    consumed: int = 0
    wraps: int = 0
    depth: int = 0
    expansions: int = 0
    nodes: int = 0
    used_positions: set[int] = field(default_factory=set)

    def visit(self, node_depth: int) -> None:
        self.nodes += 1
        self.depth = max(self.depth, node_depth)

    def consume(self, genome_length: int, max_wraps: int) -> int | None:
        """Advance the codon cursor once, counting wraps and used positions."""
        if self.cursor >= genome_length:
            self.wraps += 1
            self.cursor = 0
            if self.wraps > max_wraps:
                return None
        self.used_positions.add(self.cursor)
        self.cursor += 1
        self.consumed += 1
        self.expansions += 1
        return self.cursor - 1

    def result(
        self, genome: tuple[int, ...], phenotype: tuple[str, ...]
    ) -> MappingResult:
        return MappingResult(
            phenotype,
            genome,
            self.consumed,
            self.cursor,
            tuple(sorted(self.used_positions)),
            self.expansions,
            self.nodes,
            self.wraps,
            self.depth,
            False,
        )

    def failed(
        self,
        genome: tuple[int, ...],
        reason: str,
        observer: Callable[[MappingEvent], None] | None,
    ) -> MappingResult:
        return failure(
            genome,
            self.consumed,
            self.cursor,
            self.used_positions,
            self.expansions,
            self.nodes,
            self.wraps,
            self.depth,
            reason,
            observer,
        )
