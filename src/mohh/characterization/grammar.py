"""Static, side-effect-free analysis of a parsed BNF grammar."""

from collections import deque
from dataclasses import dataclass

from mohh.characterization.grammar_graph import cycle_components
from mohh.grammar.parser import Grammar


@dataclass(frozen=True)
class GrammarMetrics:
    nonterminal_count: int
    terminal_count: int
    production_count: int
    recursive_production_count: int
    recursive_symbol_count: int
    duplicate_production_count: int
    unreachable_symbol_count: int
    undefined_symbol_count: int
    nonproductive_symbol_count: int
    dependency_cycle_count: int
    cycle_symbol_count: int
    directly_recursive_production_count: int = 0
    directly_recursive_symbol_count: int = 0
    indirectly_recursive_production_count: int = 0
    indirectly_recursive_symbol_count: int = 0
    recursive_component_count: int = 0
    productive_recursive_component_count: int = 0
    nonproductive_recursive_component_count: int = 0


def analyze_grammar(grammar: Grammar) -> GrammarMetrics:
    """Calculate structural metrics without mutating the grammar."""
    symbols = set(grammar.productions)
    references = _references(grammar)
    reachable = _reachable(grammar.start, references)
    productive = _productive(grammar, symbols)
    direct_productions, direct_symbols = _direct_recursion(grammar)
    components = cycle_components(references, symbols)
    cyclic_symbols = _cycle_symbols(references, symbols)
    indirect_productions, indirect_symbols = _indirect_recursion(grammar, components)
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
        direct_productions,
        len(cyclic_symbols),
        duplicates,
        len(symbols - reachable),
        len(undefined),
        len(symbols - productive),
        len(components),
        len(cyclic_symbols),
        direct_productions,
        len(direct_symbols),
        indirect_productions,
        len(indirect_symbols),
        len(components),
        sum(bool(component & productive) for component in components),
        sum(not bool(component & productive) for component in components),
    )


def _direct_recursion(grammar: Grammar) -> tuple[int, set[str]]:
    result: set[str] = set()
    count = 0
    for symbol, choices in grammar.productions.items():
        marker = f"<{symbol}>"
        direct = [choice for choice in choices if marker in choice]
        count += len(direct)
        if direct:
            result.add(symbol)
    return count, result


def _indirect_recursion(
    grammar: Grammar, components: list[set[str]]
) -> tuple[int, set[str]]:
    indirect_symbols: set[str] = set()
    count = 0
    for component in components:
        for symbol in component:
            for choice in grammar.productions[symbol]:
                references = {token[1:-1] for token in choice if _is_nonterminal(token)}
                if references & component and f"<{symbol}>" not in choice:
                    count += 1
                    indirect_symbols.add(symbol)
    return count, indirect_symbols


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
    return len(cycle_components(references, symbols))


def _cycle_symbols(references: dict[str, set[str]], symbols: set[str]) -> set[str]:
    return {
        symbol
        for component in cycle_components(references, symbols)
        for symbol in component
    }


def _is_nonterminal(token: str) -> bool:
    return token.startswith("<") and token.endswith(">")
