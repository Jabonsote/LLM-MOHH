"""Isolated synthetic checks independent of search instances and RNG."""

from hashlib import sha256

import numpy as np

from mohh.infrastructure.permutation_source_artifact import PermutationSourceArtifact
from mohh.infrastructure.sandbox import SandboxExecutor, SandboxPolicy
from mohh.infrastructure.sandboxed_permutation import (
    Permutation,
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
    insensitive = {"A", "B"}
    reversed_copy_count = 0
    identical_pair_count = 0
    pair_count = 0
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
                pair_count += 1
                child_tuples = []
                for child in (child_a, child_b):
                    child_count += 1
                    child_tuple = tuple(child.tolist())
                    child_tuples.append(child_tuple)
                    reversed_copy_count += child_tuple in (
                        tuple(first[::-1].tolist()),
                        tuple(second[::-1].tolist()),
                    )
                    novel_offspring |= child_tuple not in parent_values
                identical_pair_count += child_tuples[0] == child_tuples[1]
            if size >= 7 and insensitive:
                insensitive.intersection_update(_insensitive_parents(operator, pairs))
    except SandboxedOperatorError as error:
        raise ValueError("sandbox execution failed") from error
    finally:
        operator.close()
    observation = ""
    if not novel_offspring:
        observation = "Synthetic probes produced only parent copies."
    elif child_count and reversed_copy_count == child_count:
        observation = "Synthetic probes produced only reversed parent copies."
    elif pair_count and identical_pair_count == pair_count:
        observation = "Synthetic probes produced identical sibling children."
    if insensitive:
        observation += (
            f" Changing parent {'/'.join(sorted(insensitive))} had no effect on probes."
        )
    return digest.hexdigest(), observation.strip()


def _insensitive_parents(
    operator: SandboxedPermutationCrossover,
    pairs: tuple[tuple[Permutation, Permutation], ...],
) -> list[str]:
    # Replay the same seeds while varying each parent independently.
    baseline = operator.cross_batch(pairs, np.random.default_rng(42))
    insensitive = []
    for index, label in enumerate(("A", "B")):
        variants = tuple(
            (np.roll(a, 3), b) if index == 0 else (a, np.roll(b, 3)) for a, b in pairs
        )
        changed = operator.cross_batch(variants, np.random.default_rng(42))
        if np.array_equal(baseline, changed):
            insensitive.append(label)
    return insensitive
