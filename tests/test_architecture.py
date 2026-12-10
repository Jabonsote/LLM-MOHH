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
    imports = {module: set() for module in files}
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
            imports[module].update(names)
            graph[module].update(
                name for name in names if name in graph and name != module
            )
    assert not has_cycle(graph)
    _assert_package_does_not_import(graph, "mohh.problems", "mohh.cli.main")
    _assert_package_does_not_import(graph, "mohh.problems", "mohh.adapters")
    _assert_package_does_not_import(graph, "mohh.problems", "mohh.infrastructure")
    _assert_package_does_not_import(graph, "mohh.grammar", "mohh.moea")
    _assert_package_does_not_import(graph, "mohh.grammar", "mohh.infrastructure")
    _assert_package_does_not_import(graph, "mohh.ranking", "mohh.search")
    _assert_package_does_not_import(graph, "mohh.ranking", "mohh.infrastructure")
    _assert_package_does_not_import(graph, "mohh.operators", "pymoo", imports=imports)
    _assert_package_does_not_import(graph, "mohh.operators", "mohh.infrastructure")
    _assert_package_does_not_import(graph, "mohh.search", "mohh.cli.main")
    for domain in (
        "mohh.problems.mqap",
        "mohh.core.fronts",
        "mohh.operators.classical",
        "mohh.core.identity",
    ):
        _assert_package_does_not_import(graph, domain, "mohh.cli.main")
    root_modules = {
        module
        for module in graph
        if module.startswith("mohh.")
        and module.count(".") == 1
        and files[module].name != "__init__.py"
    }
    allowed = {"mohh._llamea_experiment_parsing"}
    assert root_modules <= allowed, (
        f"unexpected flat modules at the package root: {sorted(root_modules - allowed)}"
    )


def _assert_package_does_not_import(graph, package, forbidden, *, imports=None):
    source = graph if imports is None else imports
    imported = {
        dependency
        for module, dependencies in source.items()
        if module == package or module.startswith(f"{package}.")
        for dependency in dependencies
    }
    assert all(
        dependency != forbidden and not dependency.startswith(f"{forbidden}.")
        for dependency in imported
    ), f"{package} imports forbidden dependency {forbidden}"


def test_dependency_rule_detects_forbidden_package_edge():
    graph = {"mohh.problems.mqap": {"mohh.adapters.pymoo_problem"}}
    try:
        _assert_package_does_not_import(graph, "mohh.problems", "mohh.adapters")
    except AssertionError:
        return
    raise AssertionError("forbidden package dependency was not detected")
