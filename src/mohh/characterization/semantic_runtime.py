"""Execution and aggregation helpers for semantic characterization."""

from hashlib import sha256

import numpy as np
from numpy.typing import NDArray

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
                _is_permutation(first_child, len(first)),
                _is_permutation(second_child, len(first)),
            ),
            (
                _is_clone(first_child, first, second),
                _is_clone(second_child, first, second),
            ),
            (_hamming(first_child, first), _hamming(second_child, first)),
            (_hamming(first_child, second), _hamming(second_child, second)),
            signature((first_child, second_child)),
            None,
        )
    except (TypeError, ValueError, IndexError) as error:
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
        "",
        error,
    )


def _unchanged(
    current: tuple[Permutation, Permutation], before: tuple[Permutation, Permutation]
) -> bool:
    return all(np.array_equal(now, old) for now, old in zip(current, before))


def _is_clone(child: Permutation, first: Permutation, second: Permutation) -> bool:
    return bool(np.array_equal(child, first) or np.array_equal(child, second))


def _is_permutation(values: Permutation, size: int) -> bool:
    return (
        values.ndim == 1
        and len(values) == size
        and np.array_equal(np.sort(values), np.arange(size, dtype=np.int64))
    )


def _hamming(first: Permutation, second: Permutation) -> int:
    if first.shape != second.shape:
        return max(first.size, second.size)
    return int(np.count_nonzero(first != second))


def signature(children: tuple[Permutation, Permutation]) -> str:
    payload = b"|".join(child.tobytes() for child in children)
    return sha256(payload).hexdigest()
