"""Isolated synthetic checks independent of search instances and RNG."""

from dataclasses import replace
from hashlib import sha256

import numpy as np

from mohh.infrastructure.permutation_source_artifact import PermutationSourceArtifact
from mohh.infrastructure.sandbox import SandboxExecutor, SandboxPolicy
from mohh.infrastructure.sandboxed_permutation import (
    Permutation,
    SandboxedOperatorError,
    SandboxedPermutationCrossover,
)
from mohh.search.llamea.errors import ProbeFailure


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
    # Synthetic batches contain at most 12 matings, unlike a full MOEA run.
    probe_policy = replace(policy, max_seconds=min(5.0, policy.max_seconds))
    operator = SandboxedPermutationCrossover(candidate.source, sandbox, probe_policy)
    rng = np.random.default_rng(0)
    digest = sha256(b"llamea-behavior-v2")
    novel_offspring = False
    insensitive = {(i, label) for i in range(2) for label in ("A", "B")}
    inherited = set()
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
            children, sensitivity = _probe_pairs(operator, pairs, size >= 7)
            digest.update(np.asarray(children, dtype="<i8").tobytes())
            for (first, second), (child_a, child_b) in zip(
                pairs, children, strict=True
            ):
                parent_values = (tuple(first.tolist()), tuple(second.tolist()))
                pair_count += 1
                child_tuples = []
                for i, child in enumerate((child_a, child_b)):
                    for label, parent in (("A", first), ("B", second)):
                        if np.any((first != second) & (child == parent)):
                            inherited.add((i, label))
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
                insensitive.intersection_update(sensitivity)
        # Keep historical fingerprints stable and reuse the open sandbox.
        _check_larger_inputs(operator, rng)
    except SandboxedOperatorError as error:
        stderr = error.stderr.decode("utf-8", errors="replace").strip()[-500:]
        detail = f" (exit {error.returncode}): {stderr}" if stderr else ""
        raise ProbeFailure(
            "ProbeExecutionError", f"sandbox execution failed{detail}"
        ) from error
    except ValueError as error:
        if "sandbox crossover must return two valid permutations" in str(error):
            raise ProbeFailure("InvalidOffspring", str(error)) from error
        raise
    finally:
        operator.close()
    return digest.hexdigest(), _observation(
        novel_offspring,
        reversed_copy_count == child_count,
        identical_pair_count == pair_count,
        insensitive,
        inherited,
    )


def _check_larger_inputs(
    operator: SandboxedPermutationCrossover, rng: np.random.Generator
) -> None:
    for size in (10, 20, 50, 100):
        a = rng.permutation(size)
        b = a.copy()
        b[: size // 2] = rng.permutation(b[: size // 2])
        operator.cross_batch(
            ((a, a), (a, a[::-1]), (a, b), (a, rng.permutation(size))), rng
        )


def _observation(
    novel: bool,
    reversed_only: bool,
    identical: bool,
    insensitive: set[tuple[int, str]],
    inherited: set[tuple[int, str]],
) -> str:
    observation = ""
    if not novel:
        return "Synthetic probes produced only parent copies."
    if reversed_only:
        observation = "Synthetic probes produced only reversed parent copies."
    elif identical:
        observation = "Synthetic probes produced identical sibling children."
    for i in range(2):
        for label in ("A", "B"):
            if (i, label) in insensitive:
                observation += (
                    f" Changing parent {label} had no effect on child {i + 1}."
                )
            elif (i, label) not in inherited:
                observation += (
                    f" Child {i + 1} inherited no distinct {label} assignments."
                )
    return observation.strip()


def _insensitive_parents(
    operator: SandboxedPermutationCrossover,
    pairs: tuple[tuple[Permutation, Permutation], ...],
) -> list[tuple[int, str]]:
    return _probe_pairs(operator, pairs, True)[1]


def _probe_pairs(
    operator: SandboxedPermutationCrossover,
    pairs: tuple[tuple[Permutation, Permutation], ...],
    check_sensitivity: bool,
) -> tuple[tuple[tuple[Permutation, Permutation], ...], list[tuple[int, str]]]:
    """Batch baseline and one-parent variants under the same operator seed."""
    count = len(pairs)
    probes = list(pairs)
    if check_sensitivity:
        for parent_index in range(2):
            probes.extend(
                (np.roll(first, 3), second)
                if parent_index == 0
                else (first, np.roll(second, 3))
                for first, second in pairs
            )
    children = operator.cross_batch(probes, _ProbeSeed())
    baseline = children[:count]
    insensitive = []
    labels = ("A", "B") if check_sensitivity else ()
    for index, label in enumerate(labels):
        changed = children[count * (index + 1) : count * (index + 2)]
        for child in range(2):
            if all(
                np.array_equal(a[child], b[child])
                for a, b in zip(baseline, changed, strict=True)
            ):
                insensitive.append((child, label))
    return baseline, insensitive


class _ProbeSeed:
    """Use one fixed operator seed so parent changes are the only variable."""

    def integers(self, low: int, high: int | None = None, dtype: object = None) -> int:
        return min(3, low - 1) if high is None else 42
