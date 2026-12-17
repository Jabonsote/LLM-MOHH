"""Validation regressions for semantic characterization contracts."""

import pytest

from mohh.characterization.semantic_contracts import ParentPair, SemanticRecord


def _record(**overrides) -> SemanticRecord:
    values = {
        "operator": "cx",
        "pair_index": 0,
        "repetition": 0,
        "valid": (True, True),
        "clones": (False, False),
        "hamming_to_first": (0, 0),
        "hamming_to_second": (0, 0),
        "kendall_to_first": (0, 0),
        "kendall_to_second": (0, 0),
        "adjacency_to_first": (0, 0),
        "adjacency_to_second": (0, 0),
        "signature": "sig",
        "error": None,
    }
    values.update(overrides)
    return SemanticRecord(**values)


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ((), ()),
        ((0, 1), (0, 1, 2)),
        ((True, 0), (1, 0)),
        ((0, 0), (0, 1)),
        ((0, 1), (0, 2)),
    ],
)
def test_parent_pair_rejects_invalid_permutations(first, second):
    with pytest.raises(ValueError):
        ParentPair(first, second)


def test_parent_pair_accepts_valid_permutation():
    pair = ParentPair((0, 1, 2), (2, 1, 0))

    assert pair.first == (0, 1, 2)
    assert pair.second == (2, 1, 0)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"operator": ""}, "operator identity is required"),
        ({"pair_index": True}, "pair index"),
        ({"pair_index": -1}, "pair index"),
        ({"repetition": True}, "repetition"),
        ({"repetition": -1}, "repetition"),
        ({"valid": (True, False, True)}, "flags must contain two booleans"),
        ({"valid": (True, 0)}, "flags must contain two booleans"),
        ({"clones": (False, False, False)}, "flags must contain two booleans"),
        ({"hamming_to_first": (-1, 0)}, "two non-negative integers"),
        ({"kendall_to_second": (0, True)}, "two non-negative integers"),
        ({"signature": None}, "signature must be a string"),
        ({"signature": "", "error": None}, "require a signature"),
        ({"signature": "", "error": ""}, "errors must be non-empty"),
        ({"signature": "", "error": True}, "errors must be non-empty"),
    ],
)
def test_semantic_record_rejects_invalid_fields(overrides, message):
    with pytest.raises(ValueError, match=message):
        _record(**overrides)


def test_semantic_record_accepts_failure_without_signature():
    record = _record(signature="", error="bad")

    assert record.error == "bad"
