"""Static validation boundary for untrusted LLM-generated source.

References:
- P. J. Olausson, J. P. Inala, C. Wang, J. Gao, A. Solar-Lezama, "Is
  Self-Repair a Silver Bullet for Code Generation?", ICLR 2024
  (https://arxiv.org/abs/2306.09896) -- repair quality depends on the
  diagnostic, not on the number of blind retries.
- X. Chen, M. Lin, N. Schärli, D. Zhou, "Teaching Large Language Models to
  Self-Debug", 2023 (https://arxiv.org/abs/2304.05128) -- feedback-driven
  debugging improves generated code validity.
"""

import ast
import re
from dataclasses import dataclass

_FENCE = re.compile(r"```(?:python|py)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_FENCE_OPEN = re.compile(r"```(?:python|py)?\s*\n(.*)", re.DOTALL | re.IGNORECASE)
_THINK = re.compile(r"<(think|thinking|reasoning)>.*?</\1>", re.DOTALL | re.IGNORECASE)
_STRAY_THINK = re.compile(r"</?(?:think|thinking|reasoning)>", re.IGNORECASE)
_MAIN_GUARD = re.compile(
    r"^\s*if __name__\s*={1,2}\s*['\"]__main__['\"]\s*:.*$",
    re.MULTILINE | re.DOTALL,
)
_RANGE_SUM = re.compile(
    r"range\(((?:[^()]|\([^()]*\))*)\)\s*\+\s*range\(((?:[^()]|\([^()]*\))*)\)"
)
_ARRAY_METHOD = re.compile(r"(?<!list\()\b([xy])\.(index|pop)\(")
_OPENERS = {"(": ")", "[": "]", "{": "}"}
_CLOSERS = frozenset(")]}")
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


def strip_reasoning(response: str) -> str:
    """Remove reasoning blocks so only the answer remains."""
    if not response:
        return response
    return _STRAY_THINK.sub("", _THINK.sub("", response)).strip()


def extract_source(response: str) -> str:
    """Extract, repair and normalize one Python block without executing it."""
    if not response or not response.strip():
        raise ValueError("generated response does not contain source")
    text = strip_reasoning(response)
    blocks = _FENCE.findall(text)
    if len(blocks) > 1:
        raise ValueError("generated response contains multiple code blocks")
    if blocks:
        source = blocks[0]
    else:
        unclosed = _FENCE_OPEN.search(text)
        source = unclosed.group(1) if unclosed else text
    if "def " in source or "import " in source or "class " in source:
        source = _repair_source(source)
    if not source.strip():
        raise ValueError("generated response does not contain source")
    return str(source)


def _repair_source(source: str) -> str:
    """Drop prose and main guards, balance truncation and fix common mistakes."""
    kept: list[str] = []
    started = False
    for line in source.splitlines():
        if not started and not line.strip():
            continue
        if not started and not line.startswith(
            ("import ", "from ", "def ", "class ", "#", "@", "    ", "\t")
        ):
            continue
        started = True
        kept.append(line)
    code = _MAIN_GUARD.sub("", "\n".join(kept)).strip()
    code = _close_unbalanced(code)
    code = _RANGE_SUM.sub(r"list(range(\1)) + list(range(\2))", code)
    return _ARRAY_METHOD.sub(r"list(\1).\2(", code)


def _close_unbalanced(code: str) -> str:
    """Append missing closers for truncated generations (strings/comments aware)."""
    stack: list[str] = []
    index, length = 0, len(code)
    while index < length:
        if code.startswith('"""', index) or code.startswith("'''", index):
            quote = code[index : index + 3]
            end = code.find(quote, index + 3)
            index = length if end == -1 else end + 3
            continue
        character = code[index]
        if character in ('"', "'"):
            cursor = index + 1
            while cursor < length:
                if code[cursor] == "\\":
                    cursor += 2
                    continue
                if code[cursor] == character:
                    break
                cursor += 1
            index = cursor + 1
            continue
        if character == "#":
            newline = code.find("\n", index)
            index = length if newline == -1 else newline + 1
            continue
        if character in _OPENERS:
            stack.append(character)
        elif character in _CLOSERS and stack and _OPENERS[stack[-1]] == character:
            stack.pop()
        index += 1
    return code + "".join(_OPENERS[item] for item in reversed(stack))


def normalize_entrypoint(source: str, function_name: str = "crossover") -> str:
    """Alias a single sensibly named two-argument function as the entrypoint."""
    try:
        tree = ast.parse(source, mode="exec")
    except SyntaxError:
        return source
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    names = {node.name for node in functions}
    if function_name in names:
        return source
    candidates = [
        node
        for node in functions
        if len(node.args.args) == 2 and not node.name.startswith("_")
    ]
    if len(candidates) != 1:
        return source
    return (
        source.rstrip()
        + f"\n\n# Entrypoint alias generated by the LLaMEA repair pipeline\n"
        f"{function_name} = {candidates[0].name}\n"
    )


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
