"""Bounded, deterministic expansion of BNF genomes."""

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field

from mohh.grammar.mapping_support import (
    MappingResult,
    emit,
    failed,
    failure,
)
from mohh.grammar.observability import MappingEvent
from mohh.grammar.parser import Grammar

__all__ = ["MappingResult", "map_genome"]


@dataclass
class _MappingState:
    """Mutable accounting for one mapping attempt."""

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


def _validate_limits(max_wraps: int, max_depth: int) -> None:
    if any(type(value) is not int for value in (max_wraps, max_depth)):
        raise ValueError("mapping limits must be integers")
    if max_wraps < 0 or max_depth < 0:
        raise ValueError("mapping limits must be non-negative")


def _select_production(
    grammar: Grammar,
    token: str,
    node_depth: int,
    genome: tuple[int, ...],
    max_wraps: int,
    max_depth: int,
    pending: deque[tuple[str, int]],
    state: _MappingState,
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
    if state.cursor >= len(genome):
        state.wraps += 1
        state.cursor = 0
        if state.wraps > max_wraps:
            return state.failed(genome, "WRAP_LIMIT", observer)

    state.used_positions.add(state.cursor)
    codon = genome[state.cursor]
    choice_index = codon % len(choices)
    state.cursor += 1
    state.consumed += 1
    state.expansions += 1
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
        ),
    )
    return choices[choice_index]


def map_genome(
    grammar: Grammar,
    genome: tuple[int, ...],
    *,
    max_wraps: int = 2,
    max_depth: int = 32,
    observer: Callable[[MappingEvent], None] | None = None,
) -> MappingResult:
    """Expand a genome without evaluating generated code."""
    _validate_limits(max_wraps, max_depth)
    emit(observer, MappingEvent("mapping_started", 0, pending=1))
    if not genome:
        return failed(
            observer,
            MappingResult(None, genome, 0, 0, (), 0, 0, 0, 0, True, "EMPTY_GENOME"),
        )
    pending: deque[tuple[str, int]] = deque([(f"<{grammar.start}>", 0)])
    output: list[str] = []
    state = _MappingState()
    while pending:
        token, node_depth = pending.popleft()
        state.visit(node_depth)
        if not (token.startswith("<") and token.endswith(">")):
            output.append(token)
            continue
        choice = _select_production(
            grammar,
            token,
            node_depth,
            genome,
            max_wraps,
            max_depth,
            pending,
            state,
            observer,
        )
        if isinstance(choice, MappingResult):
            return choice
        pending.extendleft((item, node_depth + 1) for item in reversed(choice))
    result = state.result(genome, tuple(output))
    emit(observer, MappingEvent("mapping_completed", state.expansions, pending=0))
    return result
