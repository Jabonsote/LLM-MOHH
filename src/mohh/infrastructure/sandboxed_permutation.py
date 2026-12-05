"""Permutation crossover adapter that keeps generated source out of process."""

from __future__ import annotations

import ast
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from mohh.infrastructure.code_validation import validate_source
from mohh.infrastructure.sandbox import (
    SandboxExecutor,
    SandboxPolicy,
    SandboxUnavailable,
)
from mohh.operators.permutation import PairOperator

Permutation = NDArray[np.int64]
_RESULT_MARKER = "__MOHH_OPERATOR_RESULT__"


class SandboxedOperatorError(RuntimeError):
    """Bounded diagnostic for an operator process that exits unsuccessfully."""

    def __init__(self, returncode: int, stderr: bytes) -> None:
        self.returncode = returncode
        self.stderr = stderr
        super().__init__("generated crossover failed inside the sandbox")


class SandboxedPermutationCrossover:
    """Execute one generated two-child crossover in an isolated process."""

    def __init__(
        self,
        source: str,
        executor: SandboxExecutor,
        policy: SandboxPolicy,
        function_name: str = "crossover",
    ) -> None:
        if not function_name.isidentifier() or function_name.startswith("_"):
            raise ValueError("generated crossover function name is invalid")
        validation = validate_source(source)
        _validate_entrypoint(validation.source, function_name)
        self.source = validation.source
        self._executor = executor
        self._policy = policy
        self._function_name = function_name

    def __call__(
        self, first: Permutation, second: Permutation, rng: object
    ) -> tuple[Permutation, Permutation]:
        return self.cross_batch(((first, second),), rng)[0]

    def cross_batch(
        self,
        parent_pairs: Sequence[tuple[Permutation, Permutation]],
        rng: object,
    ) -> tuple[tuple[Permutation, Permutation], ...]:
        """Evaluate a pymoo mating batch with one isolated process launch."""
        if not parent_pairs:
            return ()
        first_parent, second_parent = parent_pairs[0]
        size = len(first_parent)
        for first, second in parent_pairs:
            _validate_parent_pair(first, second)
            if len(first) != size:
                raise ValueError("all parent pairs in a batch must have equal size")
        seeds = tuple(_next_operator_seed(rng) for _ in parent_pairs)
        payload = _build_batch_source(
            self.source,
            self._function_name,
            parent_pairs,
            seeds,
        )
        result = self._executor.execute(payload, self._policy)
        stdout = getattr(result, "stdout", None)
        returncode = getattr(result, "returncode", None)
        if type(stdout) is not bytes or type(returncode) is not int:
            raise SandboxUnavailable("sandbox returned a malformed result")
        if returncode != 0:
            stderr = getattr(result, "stderr", b"")
            if type(stderr) is not bytes:
                stderr = b""
            raise SandboxedOperatorError(returncode, stderr)
        results = _parse_batch(stdout, len(parent_pairs), size)
        return tuple(
            (
                np.asarray(children[0], dtype=np.int64),
                np.asarray(children[1], dtype=np.int64),
            )
            for children in results
        )


def sandboxed_permutation_crossover(
    source: str,
    executor: SandboxExecutor,
    policy: SandboxPolicy,
    function_name: str = "crossover",
) -> PairOperator:
    """Create the callable crossover accepted by the shared MOEA adapter."""
    return SandboxedPermutationCrossover(source, executor, policy, function_name)


def _build_batch_source(
    source: str,
    function_name: str,
    parent_pairs: Sequence[tuple[Permutation, Permutation]],
    seeds: Sequence[int],
) -> str:
    payload = [
        (first.tolist(), second.tolist(), seed)
        for (first, second), seed in zip(parent_pairs, seeds, strict=True)
    ]
    return (
        f"{source}\n"
        f"_inputs = {payload!r}\n"
        f"_results = [{function_name}(a, b, seed) for a, b, seed in _inputs]\n"
        f"print({_RESULT_MARKER!r} + repr(_results))\n"
    )


def _parse_batch(
    stdout: bytes, expected_count: int, size: int
) -> tuple[tuple[list[int], list[int]], ...]:
    try:
        output = stdout.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ValueError("sandbox output is not UTF-8") from error
    marked = [
        line[len(_RESULT_MARKER) :]
        for line in output.splitlines()
        if line.startswith(_RESULT_MARKER)
    ]
    if len(marked) != 1:
        raise ValueError("sandbox must return exactly one crossover result")
    try:
        value = ast.literal_eval(marked[0])
    except (SyntaxError, ValueError) as error:
        raise ValueError("sandbox crossover result is not a literal") from error
    if not isinstance(value, (tuple, list)) or len(value) != expected_count:
        raise ValueError("sandbox crossover returned an invalid batch")
    children = tuple(_parse_children(item, size) for item in value)
    return children


def _parse_children(value: object, size: int) -> tuple[list[int], list[int]]:
    if (
        not isinstance(value, (tuple, list))
        or len(value) != 2
        or any(not _is_valid_permutation(child, size) for child in value)
    ):
        raise ValueError("sandbox crossover must return two valid permutations")
    return value[0], value[1]


def _is_valid_permutation(value: object, size: int) -> bool:
    return (
        isinstance(value, (tuple, list))
        and len(value) == size
        and all(type(item) is int for item in value)
        and sorted(value) == list(range(size))
    )


def _validate_parent_pair(first: Permutation, second: Permutation) -> None:
    if (
        not isinstance(first, np.ndarray)
        or not isinstance(second, np.ndarray)
        or first.ndim != 1
        or second.ndim != 1
        or len(first) == 0
        or len(first) != len(second)
        or first.dtype.kind not in "iu"
        or second.dtype.kind not in "iu"
        or not np.array_equal(np.sort(first), np.arange(len(first)))
        or not np.array_equal(np.sort(second), np.arange(len(second)))
    ):
        raise ValueError("parents must be nonempty compatible permutations")


def _validate_entrypoint(source: str, function_name: str) -> None:
    tree = ast.parse(source, mode="exec")
    executable = [
        node
        for node in tree.body
        if not (
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            or (
                isinstance(node, ast.Expr)
                and isinstance(node.value, ast.Constant)
                and isinstance(node.value.value, str)
            )
        )
    ]
    if executable:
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


def _next_operator_seed(rng: object) -> int:
    draw = getattr(rng, "integers", None)
    if not callable(draw):
        raise TypeError("crossover RNG must provide integers(low, high)")
    seed = draw(0, 2**32, dtype=np.uint64)
    if isinstance(seed, np.generic):
        seed = seed.item()
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("crossover RNG returned an invalid operator seed")
    return seed
