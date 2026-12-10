"""Tests for reproducible initial permutation sampling profiles."""

import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from mohh.experiments.final_run_sampling import _sample_population
from tests.reference.morales_source import (
    REFERENCE_COMMIT,
    REFERENCE_REPOSITORY,
    load_morales_random_key_decoder,
    load_morales_random_key_sampler,
)

MORALES_REFERENCE_ROOT = os.getenv("MORALES_REFERENCE_ROOT")
REFERENCE_AVAILABLE = (
    MORALES_REFERENCE_ROOT is not None and Path(MORALES_REFERENCE_ROOT).is_dir()
)


def test_seeded_random_key_sampler_matches_legacy_numpy_stream():
    seed = 31
    size = 8
    keys = np.random.RandomState(seed).random_sample((size, 5))
    expected = np.argsort(keys, axis=1, kind="stable").astype(np.int64)

    sampled = _sample_population(
        SimpleNamespace(n_var=5), size, seed, "morales-random-keys-seeded-v1"
    )

    np.testing.assert_array_equal(sampled, expected)
    assert all(len(np.unique(row)) == 5 for row in sampled)


@pytest.mark.skipif(
    not REFERENCE_AVAILABLE,
    reason=(
        "set MORALES_REFERENCE_ROOT to a clean checkout of "
        f"{REFERENCE_REPOSITORY}@{REFERENCE_COMMIT}"
    ),
)
@pytest.mark.parametrize(
    ("seed", "size", "n_var"), [(0, 1, 1), (31, 8, 5), (2026, 16, 11)]
)
def test_seeded_random_key_sampler_matches_pinned_morales_method(seed, size, n_var):
    original_state = np.random.get_state()
    try:
        np.random.seed(seed)
        reference_root = Path(MORALES_REFERENCE_ROOT)
        keys = load_morales_random_key_sampler(reference_root)(
            SimpleNamespace(kind="real"), n_var, size
        )
        decode = load_morales_random_key_decoder(reference_root)
        expected = np.asarray(
            [decode(SimpleNamespace(), row) for row in keys], dtype=np.int64
        )
    finally:
        np.random.set_state(original_state)

    sampled = _sample_population(
        SimpleNamespace(n_var=n_var),
        size,
        seed,
        "morales-random-keys-seeded-v1",
    )

    np.testing.assert_array_equal(sampled, expected)


def test_morales_sampler_does_not_remove_duplicate_permutations():
    sampled = _sample_population(
        SimpleNamespace(n_var=5), 64, 0, "morales-random-keys-seeded-v1"
    )

    assert len({tuple(row) for row in sampled}) < len(sampled)
