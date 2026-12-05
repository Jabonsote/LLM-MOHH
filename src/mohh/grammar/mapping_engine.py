"""Mutable accounting and production expansion for the BNF mapper."""

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field

from mohh.grammar.mapping_support import MappingResult, emit, failure
from mohh.grammar.observability import MappingEvent
from mohh.grammar.parser import Grammar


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


def validate_limits(max_wraps: int, max_depth: int) -> None:
    if any(type(value) is not int for value in (max_wraps, max_depth)):
        raise ValueError("mapping limits must be integers")
    if max_wraps < 0 or max_depth < 0:
        raise ValueError("mapping limits must be non-negative")


def select_production(
    grammar: Grammar,
    token: str,
    node_depth: int,
    genome: tuple[int, ...],
    max_wraps: int,
    max_depth: int,
    pending: deque[tuple[str, int]],
    state: MappingState,
    observer: Callable[[MappingEvent], None] | None,
) -> tuple[str, ...] | MappingResult:
    """Validate a nonterminal and consume its next codon."""
    choices = grammar.productions.get(token[1:-1])
    if choices is None:
        return state.failed(genome, "UNDEFINED_SYMBOL", observer)
    if not choices:
        return state.failed(genome, "NONPRODUCTIVE_RULE", observer)
    if node_depth >= max_depth:
        return state.failed(genome, "DEPTH_LIMIT", observer)
    codon_index = consume_codon(genome, max_wraps, state)
    if codon_index is None:
        return state.failed(genome, "WRAP_LIMIT", observer)
    choice_index = genome[codon_index] % len(choices)
    production = choices[choice_index]
    _emit_selection(
        observer,
        token,
        genome[codon_index],
        choice_index,
        len(choices),
        production,
        pending,
        state,
    )
    return production


def consume_codon(
    genome: tuple[int, ...], max_wraps: int, state: MappingState
) -> int | None:
    if state.cursor >= len(genome):
        state.wraps += 1
        state.cursor = 0
        if state.wraps > max_wraps:
            return None
    state.used_positions.add(state.cursor)
    state.cursor += 1
    state.consumed += 1
    state.expansions += 1
    return state.cursor - 1


def _emit_selection(
    observer: Callable[[MappingEvent], None] | None,
    token: str,
    codon: int,
    choice_index: int,
    alternative_count: int,
    production: tuple[str, ...],
    pending: deque[tuple[str, int]],
    state: MappingState,
) -> None:
    emit(
        observer,
        MappingEvent(
            "production_selected",
            state.expansions,
            token,
            codon,
            choice_index,
            len(pending),
            consumed=state.consumed,
            codon_cursor=state.cursor,
            wraps=state.wraps,
            depth=state.depth,
            nodes=state.nodes,
            alternative_count=alternative_count,
            production=production,
        ),
    )
