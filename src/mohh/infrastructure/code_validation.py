"""Static validation boundary for untrusted LLM-generated source."""

import ast
import re
from dataclasses import dataclass

_FENCE = re.compile(r"```(?:python|py)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_FORBIDDEN_CALLS = frozenset(
    {
        "__import__",
        "compile",
        "eval",
        "exec",
        "getattr",
        "globals",
        "input",
        "locals",
        "open",
        "setattr",
        "vars",
    }
)
_FORBIDDEN_ATTRIBUTES = frozenset({"popen", "system", "__import__"})


@dataclass(frozen=True)
class CodeValidation:
    source: str
    function_names: tuple[str, ...]
    imports: tuple[str, ...]


def extract_source(response: str) -> str:
    """Extract one Python block without executing or rewriting its contents."""
    if not response.strip():
        raise ValueError("generated response does not contain source")
    blocks = _FENCE.findall(response)
    if len(blocks) > 1:
        raise ValueError("generated response contains multiple code blocks")
    return (blocks[0] if blocks else response).strip()


def validate_source(response: str) -> CodeValidation:
    """Parse source and reject imports and known process/environment escapes."""
    source = extract_source(response)
    try:
        tree = ast.parse(source, mode="exec")
    except SyntaxError as error:
        raise ValueError("generated source is not valid Python") from error
    imports = tuple(
        node.names[0].name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import) and node.names
    ) + tuple(
        node.module or "" for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
    )
    if imports:
        raise ValueError("generated source cannot import modules")
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and _call_name(node) in _FORBIDDEN_CALLS:
            raise ValueError("generated source contains a forbidden call")
        if isinstance(node, ast.Attribute) and (
            node.attr in _FORBIDDEN_ATTRIBUTES or node.attr.startswith("__")
        ):
            raise ValueError("generated source contains a forbidden attribute")
        if isinstance(node, ast.Name) and node.id == "__builtins__":
            raise ValueError("generated source contains a forbidden name")
    functions = tuple(
        node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)
    )
    if not functions:
        raise ValueError("generated source must define a function")
    return CodeValidation(source, functions, imports)


def _call_name(node: ast.Call) -> str:
    function = node.func
    return function.id if isinstance(function, ast.Name) else ""
