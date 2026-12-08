"""Bounded, deterministic expansion of BNF genomes."""

from collections import deque
from collections.abc import Callable

from mohh.grammar._mapping_state import MappingState
from mohh.grammar.mapping_engine import select_production, validate_limits
from mohh.grammar.mapping_identity import (
    identified_observer,
    identify_phenotype,
    validate_optional_identity,
)
from mohh.grammar.mapping_support import MappingResult, emit, failed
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
    mapping_id: str | None = None,
    grammar_id: str | None = None,
) -> MappingResult:
    """Expand a genome without evaluating generated code."""
    validate_limits(max_wraps, max_depth)
    validate_optional_identity(mapping_id, "mapping")
    validate_optional_identity(grammar_id, "grammar")
    observer, grammar_fingerprint, genotype_id = identified_observer(
        observer, grammar, genome, mapping_id, grammar_id
    )
    emit(observer, MappingEvent("mapping_started", 0, pending=1))
    if not genome:
        return failed(
            observer,
            MappingResult(None, genome, 0, 0, (), 0, 0, 0, 0, True, "EMPTY_GENOME"),
        )
    pending: deque[tuple[str, int]] = deque([(f"<{grammar.start}>", 0)])
    output: list[str] = []
    state = MappingState()
    while pending:
        token, node_depth = pending.popleft()
        state.visit(node_depth)
        if not (token.startswith("<") and token.endswith(">")):
            output.append(token)
            continue
        choice = select_production(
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
    if observer is not None:
        emit(
            observer,
            MappingEvent(
                "mapping_completed",
                state.expansions,
                pending=0,
                mapping_id=mapping_id,
                grammar_id=grammar_id,
                grammar_fingerprint=grammar_fingerprint,
                genotype_id=genotype_id,
                phenotype_id=identify_phenotype(result.phenotype or ()),
            ),
        )
    return result
