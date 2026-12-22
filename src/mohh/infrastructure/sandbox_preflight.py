"""Preflight the exact execution path used by permutation operators."""

from __future__ import annotations

import numpy as np

from mohh.infrastructure.sandbox import (
    SandboxCapability,
    SandboxExecutor,
    SandboxPolicy,
    SandboxUnavailable,
    require_sandbox_result,
)
from mohh.infrastructure.sandboxed_permutation import (
    SandboxedOperatorError,
    SandboxedPermutationCrossover,
)

_PROBE_SOURCE = "def probe():\n    return 'sandbox-ready-v1'\nprint(probe())\n"
_OPERATOR_SOURCE = (
    "def crossover(parent_a, parent_b, random_seed):\n"
    "    return parent_b[:], parent_a[:]\n"
)


def probe_sandbox(
    executor: SandboxExecutor, policy: SandboxPolicy
) -> SandboxCapability:
    """Run a deterministic probe through persistent sessions when supported."""
    backend = type(executor).__name__
    try:
        if callable(getattr(executor, "open_session", None)):
            operator = SandboxedPermutationCrossover(_OPERATOR_SOURCE, executor, policy)
            try:
                children = operator.cross_batch(
                    ((np.array([0, 1]), np.array([1, 0])),),
                    np.random.default_rng(0),
                )
                if not np.array_equal(children[0][0], [1, 0]) or not np.array_equal(
                    children[0][1], [0, 1]
                ):
                    return SandboxCapability(
                        False, backend, "sandbox session probe returned wrong output"
                    )
            finally:
                operator.close()
            return SandboxCapability(True, backend)
        result = require_sandbox_result(executor.execute(_PROBE_SOURCE, policy))
    except (SandboxUnavailable, SandboxedOperatorError, ValueError, OSError) as error:
        return SandboxCapability(False, backend, str(error))
    if result.returncode != 0 or result.stdout != b"sandbox-ready-v1\n":
        return SandboxCapability(False, backend, "sandbox probe did not complete")
    return SandboxCapability(True, backend)
