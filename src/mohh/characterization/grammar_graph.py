"""Dependency graph helpers for static grammar characterization."""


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
