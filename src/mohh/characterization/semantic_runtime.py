"""Execution and aggregation helpers for semantic characterization."""

from collections.abc import Callable, Sequence
from hashlib import sha256

import numpy as np
from numpy.typing import NDArray

from mohh.characterization.distances import (
    adjacency_distance,
    hamming_distance,
    kendall_tau_distance,
)
from mohh.characterization.semantic_contracts import (
    ParentPair,
    SemanticRecord,
)
from mohh.operators.permutation import PairOperator

Permutation = NDArray[np.int64]


def observe_call(
    name: str,
    operator: PairOperator,
    pair: ParentPair,
    pair_index: int,
    repetition: int,
    rng: np.random.Generator,
) -> SemanticRecord:
    first = np.asarray(pair.first, dtype=np.int64)
    second = np.asarray(pair.second, dtype=np.int64)
    before = first.copy(), second.copy()
    try:
        children = operator(first, second, rng)
        if len(children) != 2:
            raise ValueError("crossover must return two offspring")
        first_child = np.asarray(children[0], dtype=np.int64)
        second_child = np.asarray(children[1], dtype=np.int64)
        if not _unchanged((first, second), before):
            return error_record(name, pair_index, repetition, "parents mutated")
        return SemanticRecord(
            name,
            pair_index,
            repetition,
            (
                _is_permutation(first_child, first),
                _is_permutation(second_child, first),
            ),
            (
                _is_clone(first_child, first, second),
                _is_clone(second_child, first, second),
            ),
            _distance_pair(first_child, second_child, first, hamming_distance),
            _distance_pair(first_child, second_child, second, hamming_distance),
            _distance_pair(first_child, second_child, first, kendall_tau_distance),
            _distance_pair(first_child, second_child, second, kendall_tau_distance),
            _distance_pair(first_child, second_child, first, adjacency_distance),
            _distance_pair(first_child, second_child, second, adjacency_distance),
            signature((first_child, second_child)),
            None,
        )
    except Exception as error:  # noqa: BLE001 - operator failures are observations
        return error_record(name, pair_index, repetition, str(error))


def error_record(
    name: str, pair_index: int, repetition: int, error: str
) -> SemanticRecord:
    return SemanticRecord(
        name,
        pair_index,
        repetition,
        (False, False),
        (False, False),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
        "",
        error,
    )


def _unchanged(
    current: tuple[Permutation, Permutation], before: tuple[Permutation, Permutation]
) -> bool:
    return all(np.array_equal(now, old) for now, old in zip(current, before))


def _is_clone(child: Permutation, first: Permutation, second: Permutation) -> bool:
    return bool(np.array_equal(child, first) or np.array_equal(child, second))


def _is_permutation(values: Permutation, expected: Permutation) -> bool:
    return (
        values.ndim == 1
        and len(values) == len(expected)
        and np.array_equal(np.sort(values), np.sort(expected))
    )


def _distance_pair(
    first: Permutation,
    second: Permutation,
    parent: Permutation,
    distance: Callable[[Sequence[int], Sequence[int]], int],
) -> tuple[int, int]:
    return distance(first.tolist(), parent.tolist()), distance(
        second.tolist(), parent.tolist()
    )


def signature(children: tuple[Permutation, Permutation]) -> str:
    digest = sha256()
    for child in children:
        digest.update(str(child.dtype).encode("ascii"))
        digest.update(b"/")
        digest.update(repr(child.shape).encode("ascii"))
        digest.update(b"/")
        digest.update(child.tobytes())
        digest.update(b"|")
    return digest.hexdigest()
