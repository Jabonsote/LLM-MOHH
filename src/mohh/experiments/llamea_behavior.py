"""Isolated synthetic checks independent of search instances and RNG."""

from hashlib import sha256

import numpy as np

from mohh.infrastructure.permutation_source_artifact import PermutationSourceArtifact
from mohh.infrastructure.sandbox import SandboxExecutor, SandboxPolicy
from mohh.infrastructure.sandboxed_permutation import (
    SandboxedOperatorError,
    SandboxedPermutationCrossover,
)


def behavior_fingerprint(
    candidate: PermutationSourceArtifact,
    sandbox: SandboxExecutor,
    policy: SandboxPolicy,
) -> str:
    operator = SandboxedPermutationCrossover(candidate.source, sandbox, policy)
    rng = np.random.default_rng(0)
    digest = sha256(b"llamea-behavior-v1")
    try:
        for size in (2, 7, 16):
            base = np.arange(size, dtype=np.int64)
            pairs = (
                (base, base),
                (base, np.roll(base, 1)),
                (base, base[::-1]),
                (rng.permutation(base), rng.permutation(base)),
            )
            children = operator.cross_batch(pairs, rng)
            digest.update(np.asarray(children, dtype="<i8").tobytes())
    except SandboxedOperatorError as error:
        raise ValueError("sandbox execution failed") from error
    finally:
        operator.close()
    return digest.hexdigest()
