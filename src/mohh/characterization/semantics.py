"""Small, reproducible semantic characterization for permutation crossovers."""

from typing import Mapping

import numpy as np

from mohh.characterization.semantic_contracts import (
    ParentPair,
    SemanticRecord,
    SemanticSummary,
)
from mohh.characterization.semantic_runtime import observe_call
from mohh.characterization.semantic_summary import summarize
from mohh.operators.permutation import PairOperator
from mohh.operators.registry import permutation_pair


def small_parent_bank(seed: int = 7) -> tuple[ParentPair, ...]:
    """Build a small deterministic bank independent of research datasets."""
    bank = [
        ParentPair((0, 1, 2, 3), (0, 1, 2, 3)),
        ParentPair((0, 1, 2, 3), (3, 2, 1, 0)),
        ParentPair((0, 1, 2, 3, 4), (0, 2, 4, 1, 3)),
    ]
    rng = np.random.default_rng(seed)
    first = tuple(int(value) for value in rng.permutation(6))
    second = tuple(int(value) for value in rng.permutation(6))
    return (*bank, ParentPair(first, second))


def characterize_operator(
    name: str,
    operator: PairOperator,
    parents: tuple[ParentPair, ...],
    repetitions: int = 2,
    seed: int = 11,
) -> SemanticSummary:
    """Measure functional behavior without evaluating a scientific problem."""
    if (
        type(repetitions) is not int
        or repetitions < 1
        or not isinstance(seed, (int, np.integer))
        or isinstance(seed, bool)
        or seed < 0
        or not parents
    ):
        raise ValueError(
            "repetitions must be positive, seed must be valid, and parents are required"
        )
    records: list[SemanticRecord] = []
    rng = np.random.default_rng(seed)
    for pair_index, pair in enumerate(parents):
        for repetition in range(repetitions):
            records.append(
                observe_call(name, operator, pair, pair_index, repetition, rng)
            )
    return summarize(name, records)


def characterize_classics(
    parents: tuple[ParentPair, ...] | None = None,
    repetitions: int = 2,
    seed: int = 11,
) -> Mapping[str, SemanticSummary]:
    """Characterize CX, PMX and OX through the same execution path."""
    bank = small_parent_bank() if parents is None else parents
    return {
        name: characterize_operator(
            name, permutation_pair(name), bank, repetitions, seed
        )
        for name in ("cx", "pmx", "ox")
    }
