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
    """Return recursive strongly connected components in linear time."""
    graph = {node: references.get(node, set()) & symbols for node in symbols}
    reverse: dict[str, set[str]] = {node: set() for node in symbols}
    for source, targets in graph.items():
        for target in targets:
            reverse[target].add(source)

    visited: set[str] = set()
    finished: list[str] = []
    for origin in symbols:
        if origin not in visited:
            _finish_order(origin, graph, visited, finished)

    visited.clear()
    components = []
    for origin in reversed(finished):
        if origin in visited:
            continue
        component = _collect_component(origin, reverse, visited)
        if len(component) > 1 or origin in graph[origin]:
            components.append(component)
    return components


def _finish_order(
    origin: str,
    graph: dict[str, set[str]],
    visited: set[str],
    finished: list[str],
) -> None:
    """Perform iterative depth-first traversal and record postorder."""
    stack = [(origin, iter(graph[origin]))]
    visited.add(origin)
    while stack:
        node, targets = stack[-1]
        target = next(targets, None)
        if target is None:
            finished.append(node)
            stack.pop()
        elif target not in visited:
            visited.add(target)
            stack.append((target, iter(graph[target])))


def _collect_component(
    origin: str, reverse: dict[str, set[str]], visited: set[str]
) -> set[str]:
    component = {origin}
    pending = [origin]
    visited.add(origin)
    while pending:
        for target in reverse[pending.pop()]:
            if target not in visited:
                visited.add(target)
                component.add(target)
                pending.append(target)
    return component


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
