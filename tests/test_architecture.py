"""Static architecture checks; dynamic imports need separate integration tests."""

import ast
import importlib.util
from pathlib import Path


def has_cycle(graph):
    visiting, visited = set(), set()

    def visit(node):
        if node in visiting:
            return True
        if node in visited:
            return False
        visiting.add(node)
        if any(visit(child) for child in graph[node]):
            return True
        visiting.remove(node)
        visited.add(node)
        return False

    return any(visit(node) for node in graph)


def test_cycle_detector_detects_real_cycles():
    assert has_cycle({"a": {"b"}, "b": {"a"}})
    assert not has_cycle({"a": {"b"}, "b": set()})


def test_static_project_imports_are_acyclic_and_domain_avoids_cli():
    root = Path(__file__).resolve().parents[1] / "src" / "mohh"
    files = {}
    for path in root.rglob("*.py"):
        parts = list(path.relative_to(root).with_suffix("").parts)
        if parts[-1] == "__init__":
            parts.pop()
        files[".".join(["mohh", *parts])] = path
    graph = {module: set() for module in files}
    for module, path in files.items():
        package = module if path.name == "__init__.py" else module.rpartition(".")[0]
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                base = node.module or ""
                if node.level:
                    base = importlib.util.resolve_name("." * node.level + base, package)
                names = [base, *(f"{base}.{alias.name}" for alias in node.names)]
            else:
                continue
            graph[module].update(
                name for name in names if name in graph and name != module
            )
    assert not has_cycle(graph)
    for domain in ("mohh.mqap", "mohh.fronts", "mohh.classical", "mohh.identity"):
        assert "mohh.cli" not in graph[domain]
