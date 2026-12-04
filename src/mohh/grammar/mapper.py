"""Bounded, deterministic expansion of BNF genomes."""

from collections import deque
from collections.abc import Callable

from mohh.grammar.mapping_support import (
    MappingResult,
    emit,
    failed,
    failure,
)
from mohh.grammar.observability import MappingEvent
from mohh.grammar.parser import Grammar

__all__ = ["MappingResult", "map_genome"]


def map_genome(
    grammar: Grammar,
    genome: tuple[int, ...],
    *,
    max_wraps: int = 2,
    max_depth: int = 32,
    observer: Callable[[MappingEvent], None] | None = None,
) -> MappingResult:
    """Expand a genome without evaluating generated code."""
    if max_wraps < 0 or max_depth < 0:
        raise ValueError("mapping limits must be non-negative")
    emit(observer, MappingEvent("mapping_started", 0, pending=1))
    if not genome:
        return failed(
            observer,
            MappingResult(None, genome, 0, 0, (), 0, 0, 0, 0, True, "EMPTY_GENOME"),
        )
    pending = deque([(f"<{grammar.start}>", 0)])
    output: list[str] = []
    cursor = consumed = wraps = depth = expansions = nodes = 0
    used_positions: set[int] = set()
    while pending:
        token, node_depth = pending.popleft()
        nodes += 1
        depth = max(depth, node_depth)
        if not (token.startswith("<") and token.endswith(">")):
            output.append(token)
            continue
        choices = grammar.productions.get(token[1:-1])
        if choices is None:
            return failure(
                genome,
                consumed,
                cursor,
                used_positions,
                expansions,
                nodes,
                wraps,
                depth,
                "UNDEFINED_SYMBOL",
                observer,
            )
        if not choices:
            return failure(
                genome,
                consumed,
                cursor,
                used_positions,
                expansions,
                nodes,
                wraps,
                depth,
                "NONPRODUCTIVE_RULE",
                observer,
            )
        if node_depth >= max_depth:
            return failure(
                genome,
                consumed,
                cursor,
                used_positions,
                expansions,
                nodes,
                wraps,
                depth,
                "DEPTH_LIMIT",
                observer,
            )
        if cursor >= len(genome):
            wraps += 1
            cursor = 0
            if wraps > max_wraps:
                return failure(
                    genome,
                    consumed,
                    cursor,
                    used_positions,
                    expansions,
                    nodes,
                    wraps,
                    depth,
                    "WRAP_LIMIT",
                    observer,
                )
        used_positions.add(cursor)
        choice = choices[genome[cursor] % len(choices)]
        emit(
            observer,
            MappingEvent(
                "production_selected",
                expansions,
                token,
                genome[cursor],
                genome[cursor] % len(choices),
                len(pending),
            ),
        )
        cursor += 1
        consumed += 1
        expansions += 1
        pending.extendleft((item, node_depth + 1) for item in reversed(choice))
    result = MappingResult(
        tuple(output),
        genome,
        consumed,
        cursor,
        tuple(sorted(used_positions)),
        expansions,
        nodes,
        wraps,
        depth,
        False,
    )
    emit(observer, MappingEvent("mapping_completed", expansions, pending=0))
    return result
