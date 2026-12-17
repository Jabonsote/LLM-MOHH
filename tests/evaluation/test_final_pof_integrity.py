"""Integrity tests for canonical POF fronts against JSON artifacts."""

import json
from dataclasses import replace
from hashlib import sha256

import numpy as np
import pytest

from mohh.evaluation.final import (
    FinalObservation,
    evaluate_final_budget_series,
    evaluate_final_frames,
)
from mohh.experiments import ExperimentStore, publish_final_evaluation
from mohh.experiments.final_evaluation import publish_final_evaluation_series
from mohh.experiments.final_pof import artifact_component, pof_rows


def _observation(candidate, method, instance, front):
    return FinalObservation(
        candidate_id=candidate,
        method=method,
        instance_id=instance,
        instance_sha256=sha256(instance.encode()).hexdigest(),
        dataset_split="synthetic",
        repetition=0,
        run_id=f"{candidate}-{instance}-0",
        seed=500,
        evaluator_moea_id="moead-v1",
        budget_id="budget-small-v1",
        requested_generations=1,
        objective_evaluations=4,
        completed_generations=1,
        population_size=4,
        front=np.asarray(front),
    )


def _observations():
    participants = (
        ("ge-best", "ge", 0.0),
        ("llm-best", "llamea", 1.0),
        ("cx", "cx", 2.0),
        ("pmx", "pmx", 3.0),
    )
    return tuple(
        _observation(
            candidate,
            method,
            f"instance-{instance_index}",
            [[offset, 5.0 - offset], [offset + 0.5, 4.0 - offset]],
        )
        for candidate, method, offset in participants
        for instance_index in range(2)
    )


def _payload_pof_files(payload):
    frame_id = payload["frame_id"]
    budget = artifact_component(payload["budget_id"])
    for instance_id, rows in payload["consolidated_fronts"].items():
        instance = artifact_component(instance_id)
        prefix = f"{artifact_component(frame_id)}-{budget}-{instance}"
        yield f"budgets/{budget}/raw/{instance}/{prefix}.pof", rows
        yield (
            f"budgets/{budget}/norm/{instance}/{prefix}.pof",
            payload["normalized_consolidated_fronts"][instance_id],
        )
    for run in payload["run_fronts"]:
        instance = artifact_component(run["instance_id"])
        prefix = (
            f"{artifact_component(frame_id)}-{budget}-"
            f"{instance}-run-{artifact_component(run['candidate_id'])}-"
            f"{artifact_component(run['evaluator_moea_id'])}-{run['repetition']}"
        )
        yield f"budgets/{budget}/raw/{instance}/{prefix}.pof", run["raw_front"]
        yield (
            f"budgets/{budget}/norm/{instance}/{prefix}.pof",
            run["normalized_front"],
        )
    for indicator, medians in payload["median_fronts_by_indicator"].items():
        for median in medians:
            instance = artifact_component(median["instance_id"])
            prefix = (
                f"{artifact_component(frame_id)}-{budget}-{instance}-median-"
                f"{artifact_component(median['candidate_id'])}-"
                f"{artifact_component(median['evaluator_moea_id'])}-"
                f"{artifact_component(indicator)}-{median['repetition']}"
            )
            yield f"budgets/{budget}/raw/{instance}/{prefix}.pof", median["raw_front"]
            yield (
                f"budgets/{budget}/norm/{instance}/{prefix}.pof",
                median["normalized_front"],
            )


def _assert_pof_line_by_line(run, name, rows):
    path = run.directory / "results" / name
    assert path.exists(), f"missing POF artifact {name}"
    n, m, parsed = pof_rows(path.read_bytes())
    assert n == len(rows)
    assert m == len(rows[0]) if rows else m == 0
    for line_number, (tokens, row) in enumerate(zip(parsed, rows), start=1):
        expected = tuple(f"{num:1.6e}" for num in row)
        assert tokens == expected, f"{name} line {line_number} differs"


def test_final_pof_files_are_line_by_line_integrity_checked(tmp_path):
    observations = _observations()
    frames = evaluate_final_frames(observations)
    run = ExperimentStore(tmp_path).create_run(
        {"protocol": "final-pof-integrity"}, {"dataset": "synthetic"}, seed=1
    )

    frame_records = publish_final_evaluation(run, observations, frames)
    records = run.verify_artifacts()

    pof_paths = {item["path"] for item in records if item["path"].endswith(".pof")}
    expected_paths = {
        f"results/{name}"
        for record in frame_records
        for name, _ in _payload_pof_files(
            json.loads((run.directory / record["path"]).read_text())
        )
    }
    assert pof_paths == expected_paths
    assert pof_paths

    for record in frame_records:
        payload = json.loads((run.directory / record["path"]).read_text())
        for name, rows in _payload_pof_files(payload):
            _assert_pof_line_by_line(run, name, rows)


def test_final_pof_series_is_budget_scoped(tmp_path):
    small = _observations()
    large = tuple(
        replace(
            item,
            budget_id="budget-large-v1",
            objective_evaluations=8,
            front=item.front + np.asarray([[0.25, 0.0], [0.25, 0.0]]),
        )
        for item in small
    )
    observations = small + large
    frames = evaluate_final_budget_series(observations)
    run = ExperimentStore(tmp_path).create_run(
        {"protocol": "final-pof-series"}, {"dataset": "synthetic"}, seed=2
    )

    frame_records = publish_final_evaluation_series(run, observations, frames)

    budget_folders = set()
    for record in frame_records:
        payload = json.loads((run.directory / record["path"]).read_text())
        budget_folders.add(payload["budget_id"])
    assert budget_folders == {"budget-small-v1", "budget-large-v1"}
    for record in frame_records:
        payload = json.loads((run.directory / record["path"]).read_text())
        for name, rows in _payload_pof_files(payload):
            _assert_pof_line_by_line(run, name, rows)


def test_final_pof_line_integrity_rejects_tampered_numeric_token(tmp_path):
    observations = _observations()
    frames = evaluate_final_frames(observations)
    run = ExperimentStore(tmp_path).create_run(
        {"protocol": "final-pof-tamper"}, {"dataset": "synthetic"}, seed=3
    )
    frame_records = publish_final_evaluation(run, observations, frames)

    payload = json.loads((run.directory / frame_records[0]["path"]).read_text())
    first_name, first_rows = next(iter(_payload_pof_files(payload)))
    path = run.directory / "results" / first_name
    lines = path.read_text().splitlines()
    data_index = next(i for i, line in enumerate(lines) if not line.startswith("#"))
    tokens = lines[data_index].split()
    lines[data_index] = " ".join(["9.999999e+09"] * len(tokens))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    with pytest.raises(AssertionError):
        _assert_pof_line_by_line(run, first_name, first_rows)
