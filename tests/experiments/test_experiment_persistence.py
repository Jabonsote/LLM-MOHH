"""Tests for verifiable typed experiment result artifacts."""

import json
from dataclasses import replace

import numpy as np
import pytest

from mohh.evaluation.contracts import EvaluationContext
from mohh.experiments.persistence import (
    artifact_hash,
    load_evaluation,
    load_result,
    save_result,
    verify_result,
)
from mohh.moea.checkpoints import MoeaCheckpoint
from mohh.moea.contracts import MoeaResult
from mohh.ranking import empty_archive, rank_historical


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
        initial_population=np.array([[0, 1], [1, 0]]),
        initial_objectives=np.array([[1.0, 2.0], [2.0, 1.0]]),
        adapter_setup_ns=17,
        pymoo_run_ns=23,
    )


def test_result_artifact_round_trip_and_checksum(tmp_path):
    path = save_result(tmp_path, _result(), {"experiment_id": "exp-1"})
    assert verify_result(path)
    restored = load_result(path)
    assert np.array_equal(restored.front, _result().front)
    assert np.array_equal(restored.solutions, _result().solutions)
    assert restored.evaluations == _result().evaluations
    assert restored.completed_generations == _result().completed_generations
    assert restored.adapter_setup_ns == 17
    assert restored.pymoo_run_ns == 23
    assert np.array_equal(restored.initial_population, _result().initial_population)
    assert np.array_equal(restored.initial_objectives, _result().initial_objectives)
    payload = json.loads(path.read_text())
    assert payload["metadata"] == {"experiment_id": "exp-1"}
    payload["front"][0][0] = 9.0
    path.write_text(json.dumps(payload), encoding="utf-8")
    assert not verify_result(path)


def test_checkpoint_results_round_trip_with_unreached_budget(tmp_path):
    result = _result()
    captured = replace(
        result,
        checkpoints=(
            MoeaCheckpoint(
                requested_evaluations=2,
                actual_evaluations=2,
                generation=1,
                completed_generations=0,
                population_size=2,
                front=np.array([[1.0, 2.0]]),
                solutions=np.array([[0, 1]]),
            ),
            MoeaCheckpoint(4, None, None, None, None, None, None),
        ),
    )
    path = save_result(tmp_path, captured)

    restored = load_result(path)

    assert len(restored.checkpoints) == 2
    assert restored.checkpoints[0].captured
    assert restored.checkpoints[0].actual_evaluations == 2
    assert np.array_equal(restored.checkpoints[0].front, [[1.0, 2.0]])
    assert not restored.checkpoints[1].captured


def test_load_result_rejects_tampered_artifact(tmp_path):
    path = save_result(tmp_path, _result())
    path.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid"):
        load_result(path)


def test_verify_result_rejects_duplicate_json_keys(tmp_path):
    path = tmp_path / "duplicate.result.json"
    path.write_text('{"status":"completed","status":"failed"}', encoding="utf-8")
    assert not verify_result(path)


@pytest.mark.parametrize("schema", ("moea-result-1", "moea-result-2"))
def test_legacy_result_schemas_remain_verifiable_and_loadable(tmp_path, schema):
    path = save_result(tmp_path, _result())
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["schema_version"] = schema
    if schema == "moea-result-1":
        payload.pop("adapter_setup_ns")
        payload.pop("pymoo_run_ns")
        payload.pop("initial_population")
        payload.pop("initial_objectives")
    payload.pop("checkpoints")
    payload["content_sha256"] = artifact_hash(payload)
    path.write_text(json.dumps(payload), encoding="utf-8")

    restored = load_result(path)

    if schema == "moea-result-1":
        assert restored.adapter_setup_ns is None
        assert restored.pymoo_run_ns is None
    else:
        assert restored.adapter_setup_ns == 17
        assert restored.pymoo_run_ns == 23
    assert restored.checkpoints == ()


@pytest.mark.parametrize("value", (True, -1, 1.5))
def test_verify_result_rejects_invalid_persisted_timings(tmp_path, value):
    path = save_result(tmp_path, _result())
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["adapter_setup_ns"] = value
    payload["content_sha256"] = artifact_hash(payload)
    path.write_text(json.dumps(payload), encoding="utf-8")

    assert not verify_result(path)


@pytest.mark.parametrize(
    ("population", "objectives"),
    (
        ([[0, 1]], None),
        ([[0, 1]], [[1.0]]),
        ([[0, 1, 2]], [[1.0, 2.0]]),
        ([["x", "y"]], [[1.0, 2.0]]),
    ),
)
def test_verify_result_rejects_invalid_initial_cohort(tmp_path, population, objectives):
    path = save_result(tmp_path, _result())
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["initial_population"] = population
    payload["initial_objectives"] = objectives
    payload["content_sha256"] = artifact_hash(payload)
    path.write_text(json.dumps(payload), encoding="utf-8")

    assert not verify_result(path)


def test_verify_result_rejects_nonfinite_initial_objectives(tmp_path):
    path = save_result(tmp_path, _result())
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["initial_objectives"] = [[1.0, float("nan")]]
    path.write_text(json.dumps(payload), encoding="utf-8")

    assert not verify_result(path)


def test_verify_result_rejects_structurally_invalid_payload_with_valid_hash(tmp_path):
    path = save_result(tmp_path, _result())
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["status"] = " "
    payload["content_sha256"] = artifact_hash(payload)
    path.write_text(json.dumps(payload), encoding="utf-8")
    assert not verify_result(path)


def test_verify_result_rejects_non_numeric_solutions_with_valid_hash(tmp_path):
    path = save_result(tmp_path, _result())
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["solutions"] = [["not-a-solution", "value"]]
    payload["content_sha256"] = artifact_hash(payload)
    path.write_text(json.dumps(payload), encoding="utf-8")
    assert not verify_result(path)


@pytest.mark.parametrize(
    ("field", "value"),
    (("seed", -1), ("requested_generations", 0), ("completed_generations", 3)),
)
def test_verify_result_rejects_invalid_budget_with_valid_hash(tmp_path, field, value):
    path = save_result(tmp_path, _result())
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload[field] = value
    payload["content_sha256"] = artifact_hash(payload)
    path.write_text(json.dumps(payload), encoding="utf-8")
    assert not verify_result(path)


def test_persisted_result_enters_shared_ranking_contract(tmp_path):
    path = save_result(tmp_path, _result())
    context = EvaluationContext("ctx", ("instance-a",), "nsga2", 7, "g1")
    evaluation = load_evaluation(
        path,
        candidate_id="candidate-a",
        instance_id="instance-a",
        context=context,
    )
    assert evaluation.fronts["instance-a"].tolist() == [[1.0, 2.0]]


def test_persisted_candidates_run_through_historical_ranking(tmp_path):
    first = save_result(
        tmp_path,
        MoeaResult(
            front=np.array([[1.0, 4.0]]),
            solutions=np.array([[0, 1]]),
            evaluations=4,
            generations=2,
            requested_generations=2,
            completed_generations=2,
            population_size=2,
            seed=1,
            status="completed",
        ),
    )
    second = save_result(
        tmp_path,
        MoeaResult(
            front=np.array([[2.0, 2.0]]),
            solutions=np.array([[1, 0]]),
            evaluations=4,
            generations=2,
            requested_generations=2,
            completed_generations=2,
            population_size=2,
            seed=2,
            status="completed",
        ),
    )
    context = EvaluationContext("ctx", ("instance-a",), "nsga2", 7, "g1")
    results = (
        load_evaluation(
            first,
            candidate_id="candidate-a",
            instance_id="instance-a",
            context=context,
        ),
        load_evaluation(
            second,
            candidate_id="candidate-b",
            instance_id="instance-a",
            context=context,
        ),
    )
    snapshot = rank_historical(
        results,
        {"instance-a": empty_archive(context.archive_id("instance-a"))},
        ("candidate-a", "candidate-b"),
    )
    assert snapshot.candidate_ids == ("candidate-a", "candidate-b")
    assert set(snapshot.instance_ranks["instance-a"]) == {
        "candidate-a",
        "candidate-b",
    }


def test_result_artifact_does_not_overwrite(tmp_path):
    first = save_result(tmp_path, _result())
    second = save_result(tmp_path, _result())
    assert first != second
