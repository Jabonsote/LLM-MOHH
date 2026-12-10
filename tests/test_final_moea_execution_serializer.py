"""Tests for standalone MOEA execution evidence serialization."""

import json

import numpy as np
import pytest

from mohh.experiments.final_moea_execution_serializer import (
    serialize_moea_execution,
)
from mohh.moea.checkpoints import MoeaCheckpoint


def test_serializes_run_identity_timing_and_captured_scientific_arrays() -> None:
    front = np.array([[1.25, 2.5], [3.75, 4.0]], dtype=np.float64)
    solutions = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.int32)
    checkpoint = MoeaCheckpoint(100, 104, 5, 4, 20, front, solutions)

    payload = serialize_moea_execution(
        run_id="run-17",
        identity={"candidate_id": "candidate-a", "seed": 23},
        elapsed_ns=987654,
        checkpoints=(checkpoint,),
    )

    item = payload["checkpoints"][0]
    assert payload["run_id"] == "run-17"
    assert payload["identity"] == {"candidate_id": "candidate-a", "seed": 23}
    assert payload["timing"] == {"elapsed_ns": 987654}
    assert item["status"] == "captured"
    assert item["requested_evaluations"] == 100
    assert item["actual_evaluations"] == 104
    assert item["generation"] == 5
    assert item["completed_generations"] == 4
    assert item["population_size"] == 20
    assert item["front"] == {
        "dtype": np.dtype(np.float64).str,
        "shape": [2, 2],
        "values": [[1.25, 2.5], [3.75, 4.0]],
    }
    assert item["solutions"] == {
        "dtype": np.dtype(np.int32).str,
        "shape": [2, 3],
        "values": [[1, 2, 3], [4, 5, 6]],
    }
    json.dumps(payload, allow_nan=False)


def test_keeps_uncaptured_budget_and_missing_evidence_explicit() -> None:
    captured = MoeaCheckpoint(
        100,
        100,
        5,
        4,
        20,
        np.array([[1.0, 2.0]]),
        np.array([[1, 2]]),
    )
    missing = MoeaCheckpoint(200, None, None, None, None, None, None)

    payload = serialize_moea_execution(
        run_id="run-18",
        identity={"evaluator_moea_id": "nsga2"},
        elapsed_ns=12,
        checkpoints=(captured, missing),
    )

    item = payload["checkpoints"][1]
    assert item == {
        "requested_evaluations": 200,
        "status": "not_captured",
        "actual_evaluations": None,
        "generation": None,
        "completed_generations": None,
        "population_size": None,
        "front": None,
        "solutions": None,
    }
    json.dumps(payload, allow_nan=False)


@pytest.mark.parametrize("elapsed_ns", [-1, True, 1.5])
def test_rejects_invalid_execution_duration(elapsed_ns: int) -> None:
    with pytest.raises(ValueError, match="elapsed_ns"):
        serialize_moea_execution(
            run_id="run-19",
            identity={},
            elapsed_ns=elapsed_ns,
            checkpoints=(),
        )


def test_rejects_duplicate_or_unsorted_requested_budgets() -> None:
    first = MoeaCheckpoint(100, None, None, None, None, None, None)
    duplicate = MoeaCheckpoint(100, None, None, None, None, None, None)
    later = MoeaCheckpoint(200, None, None, None, None, None, None)
    arguments = {"run_id": "run-20", "identity": {}, "elapsed_ns": 0}

    with pytest.raises(ValueError, match="unique"):
        serialize_moea_execution(**arguments, checkpoints=(first, duplicate))
    with pytest.raises(ValueError, match="sorted"):
        serialize_moea_execution(**arguments, checkpoints=(later, first))


def test_rejects_non_finite_scientific_arrays() -> None:
    invalid = MoeaCheckpoint(
        10,
        10,
        2,
        1,
        4,
        np.array([[1.0, 2.0]]),
        np.array([[np.nan, 2.0]], dtype=np.float32),
    )

    with pytest.raises(ValueError, match="non-finite"):
        serialize_moea_execution(
            run_id="run-21",
            identity={},
            elapsed_ns=0,
            checkpoints=(invalid,),
        )


def test_rejects_non_mapping_identity() -> None:
    with pytest.raises(ValueError, match="identity must be a mapping"):
        serialize_moea_execution(
            run_id="run-22",
            identity=None,
            elapsed_ns=0,
            checkpoints=(),  # type: ignore[arg-type]
        )


def test_rejects_non_scalar_identity_values() -> None:
    with pytest.raises(ValueError, match="JSON scalar"):
        serialize_moea_execution(
            run_id="run-23", identity={"candidate": []}, elapsed_ns=0, checkpoints=()
        )


def test_rejects_non_finite_identity_values() -> None:
    with pytest.raises(ValueError, match="non-finite"):
        serialize_moea_execution(
            run_id="run-24",
            identity={"score": float("nan")},
            elapsed_ns=0,
            checkpoints=(),
        )


def test_rejects_non_sequence_checkpoints() -> None:
    with pytest.raises(ValueError, match="must be a sequence"):
        serialize_moea_execution(
            run_id="run-25",
            identity={},
            elapsed_ns=0,
            checkpoints="invalid",  # type: ignore[arg-type]
        )


def test_rejects_unsupported_checkpoint_array_dtype() -> None:
    checkpoint = MoeaCheckpoint(
        1,
        1,
        2,
        1,
        2,
        np.array([[1.0, 2.0]]),
        np.array([[1j, 2j]], dtype=np.complex128),
    )
    with pytest.raises(ValueError, match="unsupported scientific array dtype"):
        serialize_moea_execution(
            run_id="run-26", identity={}, elapsed_ns=0, checkpoints=(checkpoint,)
        )


def test_rejects_captured_checkpoint_without_arrays() -> None:
    checkpoint = object.__new__(MoeaCheckpoint)
    for name, value in {
        "requested_evaluations": 1,
        "actual_evaluations": 1,
        "generation": 2,
        "completed_generations": 1,
        "population_size": 2,
        "front": None,
        "solutions": None,
    }.items():
        object.__setattr__(checkpoint, name, value)

    with pytest.raises(ValueError, match="missing front or solutions"):
        serialize_moea_execution(
            run_id="run-27", identity={}, elapsed_ns=0, checkpoints=(checkpoint,)
        )


def test_rejects_empty_run_identity() -> None:
    with pytest.raises(ValueError, match="run_id"):
        serialize_moea_execution(run_id=" ", identity={}, elapsed_ns=0, checkpoints=())
