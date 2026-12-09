"""Codec regressions for checkpointed initial-population evidence."""

import numpy as np
import pytest

from mohh.evaluation.contracts import EvaluationContext, InitialPopulationSnapshot
from mohh.evaluation.initial_population_codec import (
    encode_initial_populations,
    restore_initial_populations,
)


def _context() -> EvaluationContext:
    return EvaluationContext(
        context_id="context-1",
        instance_ids=("a", "b"),
        moea_id="moead",
        seed=7,
        budget_id="small",
    )


def _snapshot() -> InitialPopulationSnapshot:
    return InitialPopulationSnapshot(
        population=np.array([[0, 1], [1, 0]], dtype=np.int64),
        objectives=np.array([[1.0, 2.0], [2.0, 1.0]], dtype=np.float64),
    )


def test_initial_populations_encode_and_restore_roundtrip():
    snapshots = {"a": _snapshot(), "b": _snapshot()}
    encoded = encode_initial_populations(snapshots)
    restored = restore_initial_populations(encoded, _context())

    assert restored["a"].population.tolist() == [[0, 1], [1, 0]]
    assert restored["a"].objectives.tolist() == [[1.0, 2.0], [2.0, 1.0]]
    assert restored["a"].content_sha256 == snapshots["a"].content_sha256


def test_restore_rejects_unknown_instance():
    with pytest.raises(ValueError, match="unknown instance"):
        restore_initial_populations({"c": {}}, _context())


def test_restore_rejects_invalid_entry():
    with pytest.raises(ValueError, match="snapshot is invalid"):
        restore_initial_populations({"a": "bad"}, _context())


def test_restore_rejects_invalid_mapping_entry():
    with pytest.raises(ValueError, match="snapshot is invalid"):
        restore_initial_populations({"a": object()}, _context())


def test_restore_rejects_incomplete_fields():
    encoded = encode_initial_populations({"a": _snapshot()})["a"]
    del encoded["content_sha256"]

    with pytest.raises(ValueError, match="snapshot is incomplete"):
        restore_initial_populations({"a": encoded}, _context())


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("objectives_dtype", "<i4", "objectives dtype is invalid"),
        ("content_sha256", 123, "content identity is invalid"),
        ("population_dtype", 123, "array metadata is invalid"),
        ("population_shape", "bad", "array metadata is invalid"),
        ("population_dtype", "S3", "array metadata is invalid"),
        ("population_shape", [2], "array metadata is invalid"),
        ("population_shape", [0, 2], "array shape is invalid"),
        ("population_shape", [True, 2], "array shape is invalid"),
        ("population", [[0, 1], [1, 0], [2, 3]], "shape does not match"),
    ],
)
def test_restore_rejects_bad_array_metadata(field, value, message):
    encoded = encode_initial_populations({"a": _snapshot()})["a"]
    encoded[field] = value

    with pytest.raises(ValueError, match=message):
        restore_initial_populations({"a": encoded}, _context())
