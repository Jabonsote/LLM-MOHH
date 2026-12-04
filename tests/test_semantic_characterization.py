"""Tests for semantic operator characterization, independent of ranking/evaluation."""

import numpy as np
import pytest

from mohh.characterization.semantic_contracts import SemanticRecord
from mohh.characterization.semantic_runtime import signature
from mohh.characterization.semantic_summary import summarize
from mohh.characterization.semantics import (
    ParentPair,
    characterize_classics,
    characterize_operator,
    small_parent_bank,
)
from mohh.operators.permutation import permutation_pair


def test_small_bank_is_reproducible_and_contains_control_cases():
    assert small_parent_bank() == small_parent_bank()
    assert small_parent_bank()[0].first == small_parent_bank()[0].second
    assert len(small_parent_bank()) == 4


@pytest.mark.parametrize(
    "parents",
    [((0, 1), (0,)), ((0, 0), (0, 1)), ((0, 1), (1, 2))],
)
def test_parent_pair_rejects_invalid_permutations(parents):
    with pytest.raises(ValueError, match="parent permutations"):
        ParentPair(*parents)


def test_semantic_validation_accepts_nonzero_permutation_labels():
    pair = ParentPair((10, 20, 30), (30, 10, 20))
    summary = characterize_operator(
        "identity",
        lambda first, second, rng: (first, second),
        (pair,),
    )

    assert summary.valid_offspring == 4


@pytest.mark.parametrize("name", ["cx", "pmx", "ox"])
def test_classic_operator_summary_is_valid(name):
    summary = characterize_operator(name, permutation_pair(name), small_parent_bank())
    assert summary.calls == 8
    assert summary.expected_offspring == 16
    assert summary.valid_offspring == 16
    assert summary.invalid_offspring == 0
    assert summary.unique_offspring >= 1
    assert all(
        distance >= 0
        for record in summary.records
        for distance in (*record.kendall_to_first, *record.adjacency_to_first)
    )


def test_classics_share_one_characterization_path():
    summaries = characterize_classics()
    assert set(summaries) == {"cx", "pmx", "ox"}
    assert all(summary.valid_offspring == 16 for summary in summaries.values())


def test_characterization_is_reproducible_for_same_seed():
    bank = small_parent_bank()
    left = characterize_operator("pmx", permutation_pair("pmx"), bank, seed=19)
    right = characterize_operator("pmx", permutation_pair("pmx"), bank, seed=19)
    assert left == right


def test_characterization_detects_parent_mutation():
    def mutating(first: np.ndarray, second: np.ndarray, _: object):
        first[0] = -1
        return first.copy(), second.copy()

    summary = characterize_operator(
        "bad", mutating, (ParentPair((0, 1), (1, 0)),), repetitions=1
    )
    assert summary.valid_offspring == 0
    assert summary.records[0].error == "parents mutated"


def test_characterization_records_unexpected_operator_failures():
    def failing(_first: np.ndarray, _second: np.ndarray, _rng: object):
        raise RuntimeError("operator failed")

    summary = characterize_operator(
        "bad", failing, (ParentPair((0, 1), (1, 0)),), repetitions=1
    )
    assert summary.invalid_offspring == 2
    assert summary.records[0].error == "operator failed"


def test_invalid_repetition_count_is_rejected():
    with pytest.raises(ValueError, match="positive"):
        characterize_operator("cx", permutation_pair("cx"), small_parent_bank(), 0)


@pytest.mark.parametrize(
    ("parents", "repetitions", "seed"),
    [((), 1, 1), (small_parent_bank(), True, 1), (small_parent_bank(), 1, -1)],
)
def test_characterization_rejects_invalid_profile(parents, repetitions, seed):
    with pytest.raises(ValueError, match="parents|repetitions|seed"):
        characterize_operator("cx", permutation_pair("cx"), parents, repetitions, seed)


def test_unique_offspring_counts_distinct_output_pairs_not_record_positions():
    def identity(first: np.ndarray, second: np.ndarray, _: object):
        return first.copy(), second.copy()

    summary = characterize_operator(
        "identity", identity, (ParentPair((0, 1), (1, 0)),), repetitions=3
    )
    assert summary.unique_offspring == 1


def test_semantic_signature_includes_shape_and_dtype():
    first = (np.array([0, 1], dtype=np.int64), np.array([1, 0], dtype=np.int64))
    second = (np.array([[0, 1]], dtype=np.int64), np.array([[1, 0]], dtype=np.int64))
    assert signature(first) != signature(second)


def test_summary_uses_nearest_parent_for_each_offspring():
    record = SemanticRecord(
        "test",
        0,
        0,
        (True, True),
        (False, False),
        (10, 1),
        (2, 9),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
        "signature",
        None,
    )
    summary = summarize("test", [record])
    assert summary.mean_hamming_to_nearest_parent == 1.5


def test_summary_excludes_invalid_offspring_from_distance_mean():
    record = SemanticRecord(
        "test",
        0,
        0,
        (True, False),
        (False, False),
        (2, 100),
        (4, 100),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
        "signature",
        None,
    )
    assert summarize("test", [record]).mean_hamming_to_nearest_parent == 2.0


def test_semantic_record_rejects_inconsistent_successful_measurement():
    with pytest.raises(ValueError, match="signature"):
        SemanticRecord(
            "test",
            0,
            0,
            (True, True),
            (False, False),
            (0, 0),
            (0, 0),
            (0, 0),
            (0, 0),
            (0, 0),
            (0, 0),
            "",
            None,
        )


def test_semantic_record_rejects_negative_distance():
    with pytest.raises(ValueError, match="distances"):
        SemanticRecord(
            "test",
            0,
            0,
            (True, True),
            (False, False),
            (-1, 0),
            (0, 0),
            (0, 0),
            (0, 0),
            (0, 0),
            (0, 0),
            "signature",
            None,
        )
