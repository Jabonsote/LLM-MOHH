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
    return behavior_profile(candidate, sandbox, policy)[0]


def behavior_profile(
    candidate: PermutationSourceArtifact,
    sandbox: SandboxExecutor,
    policy: SandboxPolicy,
) -> tuple[str, str]:
    """Return a stable probe fingerprint and a short qualitative observation."""
    operator = SandboxedPermutationCrossover(candidate.source, sandbox, policy)
    rng = np.random.default_rng(0)
    digest = sha256(b"llamea-behavior-v1")
    novel_offspring = False
    parent_copy_count = 0
    child_count = 0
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
            for (first, second), (child_a, child_b) in zip(
                pairs, children, strict=True
            ):
                parent_values = (tuple(first.tolist()), tuple(second.tolist()))
                for child in (child_a, child_b):
                    child_count += 1
                    child_tuple = tuple(child.tolist())
                    parent_copy_count += child_tuple in parent_values
                    novel_offspring |= child_tuple not in parent_values
    except SandboxedOperatorError as error:
        raise ValueError("sandbox execution failed") from error
    finally:
        operator.close()
    observation = ""
    if not novel_offspring:
        observation = "Synthetic probes produced only parent copies."
    elif child_count and parent_copy_count == child_count:
        observation = "Synthetic probes copied a parent on every child."
    return digest.hexdigest(), observation
