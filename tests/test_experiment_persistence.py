"""Tests for verifiable typed experiment result artifacts."""

import json

import numpy as np

from mohh.experiments.persistence import save_result, verify_result
from mohh.moea.contracts import MoeaResult


def _result() -> MoeaResult:
    return MoeaResult(
        front=np.array([[1.0, 2.0]]),
        solutions=np.array([[0, 1]]),
        evaluations=4,
        generations=2,
        requested_generations=2,
        completed_generations=2,
        population_size=2,
        seed=7,
        status="completed",
    )


def test_result_artifact_round_trip_and_checksum(tmp_path):
    path = save_result(tmp_path, _result(), {"experiment_id": "exp-1"})
    assert verify_result(path)
    payload = json.loads(path.read_text())
    assert payload["metadata"] == {"experiment_id": "exp-1"}
    payload["front"][0][0] = 9.0
    path.write_text(json.dumps(payload), encoding="utf-8")
    assert not verify_result(path)


def test_result_artifact_does_not_overwrite(tmp_path):
    first = save_result(tmp_path, _result())
    second = save_result(tmp_path, _result())
    assert first != second
