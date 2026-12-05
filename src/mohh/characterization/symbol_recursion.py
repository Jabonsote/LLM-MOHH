"""Per-symbol recursion counts derived from grammar dependency components."""

from mohh.characterization.grammar_graph import cycle_components, is_nonterminal
from mohh.grammar.parser import Grammar


def recursive_alternatives(
    grammar: Grammar,
) -> tuple[dict[str, int], dict[str, int]]:
    symbols = set(grammar.productions)
    references = {
        symbol: {
            token[1:-1]
            for choice in choices
            for token in choice
            if is_nonterminal(token)
        }
        for symbol, choices in grammar.productions.items()
    }
    components = cycle_components(references, symbols)
    component_by_symbol = {
        symbol: component for component in components for symbol in component
    }
    direct_counts = {symbol: 0 for symbol in grammar.productions}
    indirect_counts = {symbol: 0 for symbol in grammar.productions}
    for symbol, choices in grammar.productions.items():
        component = component_by_symbol.get(symbol, set())
        for choice in choices:
            if f"<{symbol}>" in choice:
                direct_counts[symbol] += 1
            elif _references_in(choice) & component:
                indirect_counts[symbol] += 1
    return direct_counts, indirect_counts


def _references_in(choice: tuple[str, ...]) -> set[str]:
    return {token[1:-1] for token in choice if is_nonterminal(token)}
