"""Production expansion for the BNF mapper."""

from collections import deque
from collections.abc import Callable

from mohh.grammar._mapping_state import MappingState
from mohh.grammar.mapping_support import MappingResult, emit
from mohh.grammar.observability import MappingEvent, selection_event
from mohh.grammar.parser import Grammar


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
    codon_index = state.consume(len(genome), max_wraps)
    if codon_index is None:
        return state.failed(genome, "WRAP_LIMIT", observer)
    choice_index = genome[codon_index] % len(choices)
    production = choices[choice_index]
    emit(
        observer,
        _selection(
            token,
            genome[codon_index],
            choice_index,
            choices,
            production,
            pending,
            state,
        ),
    )
    return production


def _selection(
    token: str,
    codon: int,
    choice_index: int,
    choices: tuple[tuple[str, ...], ...],
    production: tuple[str, ...],
    pending: deque[tuple[str, int]],
    state: MappingState,
) -> MappingEvent:
    return selection_event(
        token,
        codon,
        choice_index,
        len(choices),
        production,
        len(pending),
        step=state.expansions,
        consumed=state.consumed,
        codon_cursor=state.cursor,
        wraps=state.wraps,
        depth=state.depth,
        nodes=state.nodes,
    )
