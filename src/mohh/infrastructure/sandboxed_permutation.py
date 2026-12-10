"""Permutation crossover adapter that keeps generated source out of process."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from mohh.infrastructure.code_validation import validate_source
from mohh.infrastructure.sandbox import (
    SandboxExecutor,
    SandboxPolicy,
    SandboxUnavailable,
)
from mohh.infrastructure.sandboxed_permutation_protocol import (
    build_batch_source,
    next_operator_seed,
    parse_batch,
    validate_entrypoint,
    validate_parent_pair,
)
from mohh.operators.permutation import PairOperator

Permutation = NDArray[np.int64]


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
        validate_entrypoint(validation.source, function_name)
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
            validate_parent_pair(first, second)
            if len(first) != size:
                raise ValueError("all parent pairs in a batch must have equal size")
        seeds = tuple(next_operator_seed(rng) for _ in parent_pairs)
        payload = build_batch_source(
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
        results = parse_batch(stdout, len(parent_pairs), size)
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
