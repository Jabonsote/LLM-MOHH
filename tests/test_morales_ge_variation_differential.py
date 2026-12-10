"""Differential checks against the pinned Morales GE variation source.

The reference is ``e68afe1fef6ea18b8fe6ad8d16d9a3bcb0e49bf1``: the original
``KPointCrossover.run`` and ``BitFlipMutation.run`` are compiled from the
checkout and compared with the bounded reproductions in
``mohh.search.ge.morales_variation``. Both sides receive the same random
draws, so a mismatch would mean a logic difference, not an RNG difference.
"""

import os
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from mohh.search.ge.morales_variation import bit_flip_mutation, k_point_crossover
from tests.reference.morales_source import load_morales_ge_variation_functions

REFERENCE_ROOT = os.getenv("MORALES_REFERENCE_ROOT")
REFERENCE_AVAILABLE = REFERENCE_ROOT is not None and Path(REFERENCE_ROOT).is_dir()


@pytest.mark.skipif(
    not REFERENCE_AVAILABLE, reason="pinned Morales checkout unavailable"
)
@pytest.mark.parametrize("seed", [0, 7, 42])
@pytest.mark.parametrize("k_points", [1, 2, 3])
def test_k_point_crossover_matches_pinned_morales(seed, k_points):
    reference = load_morales_ge_variation_functions(Path(REFERENCE_ROOT))
    first, second = (10, 11, 12, 13, 14, 15), (20, 21, 22, 23, 24, 25)
    active_lengths = (6, 5)

    random.seed(seed)
    source_first, source_second = reference["k_point_crossover_run"](
        SimpleNamespace(k_points=k_points),
        list(first),
        list(second),
        list(active_lengths),
    )
    ours_first, ours_second = k_point_crossover(
        first, second, active_lengths, rng=random.Random(seed), k_points=k_points
    )

    assert tuple(source_first) == ours_first
    assert tuple(source_second) == ours_second


@pytest.mark.skipif(
    not REFERENCE_AVAILABLE, reason="pinned Morales checkout unavailable"
)
@pytest.mark.parametrize("seed", [0, 3, 42])
@pytest.mark.parametrize("probability", [0.0, 0.3, 1.0])
def test_bit_flip_mutation_matches_pinned_morales(seed, probability):
    reference = load_morales_ge_variation_functions(Path(REFERENCE_ROOT))
    codon_size = reference["codon_size"]
    genome = (0, 250, 254, 128, 3, 255)

    _install_numpy_shim(reference, np.random.default_rng(seed))
    source = reference["bit_flip_mutation_run"](
        SimpleNamespace(probability=probability, upper_limit=codon_size), list(genome)
    )
    ours = bit_flip_mutation(
        genome,
        probability=probability,
        rng=np.random.default_rng(seed),
        codon_max=codon_size,
    )

    assert tuple(source) == ours


def _install_numpy_shim(namespace, generator):
    namespace["np"] = SimpleNamespace(
        array=np.array,
        clip=np.clip,
        random=SimpleNamespace(
            rand=lambda size: generator.random(size),
            randint=lambda low, high, size: generator.integers(low, high, size=size),
        ),
    )
