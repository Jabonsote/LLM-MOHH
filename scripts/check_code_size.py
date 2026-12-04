"""Report Python size metrics without imposing artificial refactorings."""

import argparse
import ast
from pathlib import Path


def _end(node: ast.AST) -> int:
    return getattr(node, "end_lineno", getattr(node, "lineno", 0))


def collect(root: Path) -> list[tuple[str, str, int]]:
    """Return ``(path, kind, physical_lines)`` for definitions and modules."""
    rows: list[tuple[str, str, int]] = []
    for path in sorted(root.rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        tree = ast.parse(text, filename=str(path))
        rows.append((str(path), "module", len(text.splitlines())))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                kind = "class" if isinstance(node, ast.ClassDef) else "function"
                rows.append((f"{path}:{node.name}", kind, _end(node) - node.lineno + 1))
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--module-limit", type=int, default=150)
    parser.add_argument("--function-limit", type=int, default=30)
    parser.add_argument("--class-limit", type=int, default=100)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    rows = collect(args.root)
    offenders = [
        row
        for row in rows
        if row[1] == "module"
        and row[2] > args.module_limit
        or row[1] == "function"
        and row[2] > args.function_limit
        or row[1] == "class"
        and row[2] > args.class_limit
    ]
    for path, kind, lines in sorted(offenders, key=lambda row: (-row[2], row[0])):
        print(f"{kind}\t{lines}\t{path}")
    if args.check and offenders:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
