"""Dependency graph helpers for static grammar characterization."""

from collections.abc import Mapping


def is_nonterminal(token: str) -> bool:
    """Return whether one BNF token references a nonterminal symbol."""
    return token.startswith("<") and token.endswith(">")


def indirect_recursion(
    productions: Mapping[str, tuple[tuple[str, ...], ...]],
    components: list[set[str]],
) -> tuple[int, set[str]]:
    """Count recursive alternatives that reference peers in an SCC."""
    recursive_symbols: set[str] = set()
    count = 0
    for component in components:
        for symbol in component:
            for choice in productions[symbol]:
                references = {token[1:-1] for token in choice if is_nonterminal(token)}
                if references & component and f"<{symbol}>" not in choice:
                    recursive_symbols.add(symbol)
                    count += 1
    return count, recursive_symbols


def cycle_components(
    references: dict[str, set[str]], symbols: set[str]
) -> list[set[str]]:
    """Return strongly connected recursive components."""
    remaining = set(symbols)
    components: list[set[str]] = []
    while remaining:
        origin = remaining.pop()
        component = {
            item
            for item in symbols
            if reaches(origin, item, references, set())
            and reaches(item, origin, references, set())
        }
        if origin in component:
            components.append(component)
            remaining -= component
    return components


def reaches(
    origin: str, current: str, references: dict[str, set[str]], visited: set[str]
) -> bool:
    """Return whether current can reach origin through references."""
    for target in references.get(current, set()):
        if target == origin:
            return True
        if target not in visited:
            visited.add(target)
            if reaches(origin, target, references, visited):
                return True
    return False
