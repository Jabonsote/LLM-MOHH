"""Serialize and validate the bounded permutation crossover protocol."""

from __future__ import annotations

import ast
from collections.abc import Sequence
from functools import lru_cache

import numpy as np
from numpy.typing import NDArray

Permutation = NDArray[np.int64]
RESULT_MARKER = "__MOHH_OPERATOR_RESULT__"


def build_batch_source(
    source: str,
    function_name: str,
    parent_pairs: Sequence[tuple[Permutation, Permutation]],
    seeds: Sequence[int],
) -> str:
    """Build an in-sandbox program from validated source and literal inputs."""
    payload = [
        (first.tolist(), second.tolist(), seed)
        for (first, second), seed in zip(parent_pairs, seeds, strict=True)
    ]
    return (
        f"{source}\n"
        f"_inputs = {payload!r}\n"
        f"_results = [{function_name}(a, b, seed) for a, b, seed in _inputs]\n"
        f"print({RESULT_MARKER!r} + repr(_results))\n"
    )


def parse_batch(
    stdout: bytes, expected_count: int, size: int
) -> tuple[tuple[list[int], list[int]], ...]:
    """Decode and validate every child pair returned by the subprocess."""
    try:
        output = stdout.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ValueError("sandbox output is not UTF-8") from error
    marked = [
        line[len(RESULT_MARKER) :]
        for line in output.splitlines()
        if line.startswith(RESULT_MARKER)
    ]
    if len(marked) != 1:
        raise ValueError("sandbox must return exactly one crossover result")
    try:
        value = ast.literal_eval(marked[0])
    except (SyntaxError, ValueError) as error:
        raise ValueError("sandbox crossover result is not a literal") from error
    if not isinstance(value, (tuple, list)) or len(value) != expected_count:
        raise ValueError("sandbox crossover returned an invalid batch")
    return tuple(_parse_children(item, size) for item in value)


def validate_entrypoint(source: str, function_name: str) -> None:
    """Require function-only source and the documented three-argument API."""
    tree = ast.parse(source, mode="exec")
    if any(not _is_declaration(node) for node in tree.body):
        raise ValueError("generated source cannot contain top-level execution")
    entrypoints = [
        node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == function_name
    ]
    if len(entrypoints) != 1 or isinstance(entrypoints[0], ast.AsyncFunctionDef):
        raise ValueError("generated source must define one synchronous crossover")
    arguments = entrypoints[0].args
    positional = (*arguments.posonlyargs, *arguments.args)
    if (
        len(positional) != 3
        or arguments.defaults
        or arguments.kwonlyargs
        or arguments.vararg is not None
        or arguments.kwarg is not None
    ):
        raise ValueError(
            "crossover signature must be crossover(parent_a, parent_b, random_seed)"
        )


def validate_parent_pair(first: Permutation, second: Permutation) -> None:
    """Reject malformed or mismatched parent permutations."""
    if (
        not isinstance(first, np.ndarray)
        or not isinstance(second, np.ndarray)
        or first.ndim != 1
        or second.ndim != 1
        or len(first) == 0
        or len(first) != len(second)
        or first.dtype.kind not in "iu"
        or second.dtype.kind not in "iu"
        or not np.array_equal(np.sort(first), _expected_numpy(len(first)))
        or not np.array_equal(np.sort(second), _expected_numpy(len(second)))
    ):
        raise ValueError("parents must be nonempty compatible permutations")


def next_operator_seed(rng: object) -> int:
    """Draw one reproducible unsigned 32-bit seed from the MOEA RNG."""
    draw = getattr(rng, "integers", None)
    if not callable(draw):
        raise TypeError("crossover RNG must provide integers(low, high)")
    seed = draw(0, 2**32, dtype=np.uint64)
    if isinstance(seed, np.generic):
        seed = seed.item()
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("crossover RNG returned an invalid operator seed")
    return seed


def _parse_children(value: object, size: int) -> tuple[list[int], list[int]]:
    if (
        not isinstance(value, (tuple, list))
        or len(value) != 2
        or any(not _is_valid_permutation(child, size) for child in value)
    ):
        message = "sandbox crossover must return two valid permutations"
        if isinstance(value, (tuple, list)):
            for index, child in enumerate(value[:2], 1):
                if isinstance(child, (list, tuple)) and all(
                    type(x) is int for x in child
                ):
                    if not _is_valid_permutation(child, size):
                        from collections import Counter

                        counts = Counter(child)
                        duplicates = sorted(x for x, n in counts.items() if n > 1)
                        missing = sorted(set(range(size)) - counts.keys())
                        message += (
                            f". Child {index}, n={size}, "
                            f"duplicates={duplicates}, missing={missing}"
                        )
                        break
        raise ValueError(message)
    return value[0], value[1]


def _is_valid_permutation(value: object, size: int) -> bool:
    # Keep sorted() here. For the small Python lists returned by the sandbox,
    # its C implementation is faster than a Python-level bytearray loop.
    return (
        isinstance(value, (tuple, list))
        and len(value) == size
        and all(type(item) is int for item in value)
        and sorted(value) == _expected_python(size)
    )


@lru_cache(maxsize=32)
def _expected_numpy(size: int) -> NDArray[np.int64]:
    """Reuse dense permutation domains across repeated sandbox calls."""
    return np.arange(size, dtype=np.int64)


@lru_cache(maxsize=32)
def _expected_python(size: int) -> list[int]:
    """Reuse Python permutation domains while keeping validation unchanged."""
    return list(range(size))


def _is_declaration(node: ast.stmt) -> bool:
    return isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) or (
        isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Constant)
        and isinstance(node.value.value, str)
    )
