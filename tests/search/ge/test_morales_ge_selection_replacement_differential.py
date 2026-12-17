"""Differential checks against pinned Morales GE selection and replacement."""

import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from mohh.search.ge.core import replace, tournament
from tests.reference.morales_source import (
    load_morales_replacement_step,
    load_morales_tournament_run,
)

REFERENCE_ROOT = os.getenv("MORALES_REFERENCE_ROOT")
REFERENCE_AVAILABLE = REFERENCE_ROOT is not None and Path(REFERENCE_ROOT).is_dir()


class _Candidate:
    def __init__(self, candidate_id: str, fitness: float) -> None:
        self.candidate_id = candidate_id
        self.fitness = fitness
        self.is_offspring = False


class _FixedRng:
    def __init__(self, indices: tuple[int, ...]) -> None:
        self.indices = indices

    def choice(self, n: int, size: int, replace: bool = False) -> np.ndarray:
        if replace:
            raise ValueError("selection uses non-repeating samples")
        if size > len(self.indices):
            raise ValueError("not enough deterministic indices")
        return np.asarray(self.indices[:size], dtype=np.int64)


class _FakePopulation:
    def __init__(
        self,
        parents: tuple[_Candidate, ...],
        children: tuple[_Candidate, ...],
    ):
        self._parents = parents
        self._children = children
        self.individuals: list[_Candidate] = []

    def get_population(self) -> tuple[_Candidate, ...]:
        return self._parents

    def get_offspring(self) -> tuple[_Candidate, ...]:
        return self._children


@pytest.mark.skipif(
    not REFERENCE_AVAILABLE, reason="pinned Morales checkout unavailable"
)
@pytest.mark.parametrize(
    "scores,indices",
    [
        ([2.0, 1.0, 3.0, 0.5], (0, 2, 1)),
        ([2.0, 2.0, 1.0, 1.0], (3, 2, 0, 1)),
        ([0.5, 0.0, 1.0], (1, 0)),
    ],
)
def test_tournament_winner_matches_pinned_morales_selection(scores, indices):
    namespace = load_morales_tournament_run(Path(REFERENCE_ROOT))
    candidates = [
        _Candidate(f"parent-{index}", score) for index, score in enumerate(scores)
    ]
    namespace["random"] = SimpleNamespace(
        sample=lambda items, size: [items[index] for index in indices[:size]]
    )
    reference_candidate, _ = namespace["tournament_run"](
        SimpleNamespace(sample_size=len(indices)), candidates, scores
    )

    ours = tournament(
        tuple(candidates),
        size=len(indices),
        rng=_FixedRng(indices),
    )
    assert ours is reference_candidate


@pytest.mark.skipif(
    not REFERENCE_AVAILABLE, reason="pinned Morales checkout unavailable"
)
@pytest.mark.parametrize(
    "parent_scores,child_scores",
    [
        ([2.0, 1.0], [0.5, 1.5]),
        ([2.0, 2.0, 1.0], [1.0, 0.0]),
        ([3.0, 0.2], [0.1]),
    ],
)
def test_replacement_matches_pinned_morales_elitism(parent_scores, child_scores):
    reference_replace = load_morales_replacement_step(Path(REFERENCE_ROOT))
    parents = tuple(
        _Candidate(f"parent-{index}", score)
        for index, score in enumerate(parent_scores)
    )
    children = tuple(
        _Candidate(f"child-{index}", score) for index, score in enumerate(child_scores)
    )
    scores = parent_scores + child_scores

    population = _FakePopulation(parents, children)
    new_scores = reference_replace(SimpleNamespace(population=population), scores)
    expected = [candidate.candidate_id for candidate in population.individuals]

    ours = replace(parents, children)
    assert [candidate.candidate_id for candidate in ours] == expected
    assert [candidate.fitness for candidate in ours] == new_scores
    assert all(not candidate.is_offspring for candidate in ours)
