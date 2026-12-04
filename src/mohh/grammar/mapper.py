"""Bounded, deterministic expansion of BNF genomes."""

from collections.abc import Callable
from dataclasses import dataclass

from mohh.grammar.observability import MappingEvent
from mohh.grammar.parser import Grammar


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
        """Return genome positions that were not consumed by this mapping."""
        used = set(self.unique_codon_positions_used)
        return tuple(index for index in range(len(self.genome)) if index not in used)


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
    _emit(observer, MappingEvent("mapping_started", 0, pending=1))
    if not genome:
        return _failed(
            observer,
            MappingResult(None, genome, 0, 0, (), 0, 0, 0, 0, True, "EMPTY_GENOME"),
        )
    pending = [(f"<{grammar.start}>", 0)]
    output: list[str] = []
    cursor = consumed = wraps = depth = expansions = nodes = 0
    used_positions: set[int] = set()
    while pending:
        token, node_depth = pending.pop(0)
        nodes += 1
        depth = max(depth, node_depth)
        if not (token.startswith("<") and token.endswith(">")):
            output.append(token)
            continue
        choices = grammar.productions.get(token[1:-1])
        if choices is None:
            return _failure(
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
            return _failure(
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
            return _failure(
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
                return _failure(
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
        _emit(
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
        pending[0:0] = [(item, node_depth + 1) for item in choice]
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
    _emit(observer, MappingEvent("mapping_completed", expansions, pending=0))
    return result


def _failure(
    genome: tuple[int, ...],
    consumed: int,
    cursor: int,
    used: set[int],
    expansions: int,
    nodes: int,
    wraps: int,
    depth: int,
    reason: str,
    observer: Callable[[MappingEvent], None] | None,
) -> MappingResult:
    return _failed(
        observer,
        MappingResult(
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
        ),
    )


def _failed(
    observer: Callable[[MappingEvent], None] | None, result: MappingResult
) -> MappingResult:
    _emit(
        observer,
        MappingEvent("mapping_failed", result.expansions, reason=result.failure_reason),
    )
    return result


def _emit(observer: Callable[[MappingEvent], None] | None, event: MappingEvent) -> None:
    if observer is not None:
        observer(event)
