"""Static, side-effect-free analysis of a parsed BNF grammar."""

from collections import deque
from dataclasses import dataclass

from mohh.grammar.parser import Grammar


@dataclass(frozen=True)
class GrammarMetrics:
    nonterminal_count: int
    terminal_count: int
    production_count: int
    recursive_production_count: int
    duplicate_production_count: int
    unreachable_symbol_count: int
    undefined_symbol_count: int
    nonproductive_symbol_count: int
    dependency_cycle_count: int


def analyze_grammar(grammar: Grammar) -> GrammarMetrics:
    """Calculate structural metrics without mutating the grammar."""
    symbols = set(grammar.productions)
    references = _references(grammar)
    reachable = _reachable(grammar.start, references)
    productive = _productive(grammar, symbols)
    recursive = sum(
        1
        for symbol, choices in grammar.productions.items()
        if any(f"<{symbol}>" in choice for choice in choices)
    )
    duplicates = sum(
        len(choices) - len(set(choices)) for choices in grammar.productions.values()
    )
    terminals = {
        token
        for choices in grammar.productions.values()
        for choice in choices
        for token in choice
        if not _is_nonterminal(token)
    }
    undefined = {item for values in references.values() for item in values} - symbols
    return GrammarMetrics(
        len(symbols),
        len(terminals),
        sum(len(choices) for choices in grammar.productions.values()),
        recursive,
        duplicates,
        len(symbols - reachable),
        len(undefined),
        len(symbols - productive),
        _cycle_count(references, symbols),
    )


def _references(grammar: Grammar) -> dict[str, set[str]]:
    return {
        symbol: {
            token[1:-1]
            for choice in choices
            for token in choice
            if _is_nonterminal(token)
        }
        for symbol, choices in grammar.productions.items()
    }


def _reachable(start: str, references: dict[str, set[str]]) -> set[str]:
    found: set[str] = set()
    queue = deque([start])
    while queue:
        symbol = queue.popleft()
        if symbol in found:
            continue
        found.add(symbol)
        queue.extend(references.get(symbol, set()))
    return found


def _productive(grammar: Grammar, symbols: set[str]) -> set[str]:
    productive: set[str] = set()
    changed = True
    while changed:
        changed = False
        for symbol, choices in grammar.productions.items():
            if symbol in productive:
                continue
            if any(
                all(
                    not _is_nonterminal(token) or token[1:-1] in productive
                    for token in choice
                )
                for choice in choices
            ):
                productive.add(symbol)
                changed = True
    return productive & symbols


def _cycle_count(references: dict[str, set[str]], symbols: set[str]) -> int:
    return sum(1 for symbol in symbols if _reaches(symbol, symbol, references, set()))


def _reaches(
    origin: str, current: str, references: dict[str, set[str]], visited: set[str]
) -> bool:
    for target in references.get(current, set()):
        if target == origin:
            return True
        if target not in visited:
            visited.add(target)
            if _reaches(origin, target, references, visited):
                return True
    return False


def _is_nonterminal(token: str) -> bool:
    return token.startswith("<") and token.endswith(">")
