import json
import os
from pathlib import Path

import numpy as np

from mohh.core.pof_format import pof_metadata
from mohh.evaluation.final_observation import FinalObservation
from mohh.experiments._final_observation_payloads import raw_observations_payload
from scripts.analysis.merge_final_shards import (
    _completed_run_count,
    _merge_observations,
    _run_coverage,
    _run_directories,
    _write_run_pofs,
)


def _write_run(path: Path, schema: str = "final-observations-8") -> None:
    raw = path / "raw"
    raw.mkdir(parents=True)
    (path / "run.json").write_text(json.dumps({"run_id": path.name}), encoding="utf-8")
    (raw / "final-observations.json").write_text(
        json.dumps({"schema": schema, "initial_arrays": {}, "observations": []}),
        encoding="utf-8",
    )


def test_merge_keeps_each_saved_run_for_resume(tmp_path):
    shard = tmp_path / "shard-00" / "experiment" / "runs"
    _write_run(shard / "seed-0")
    _write_run(shard / "seed-0-run-02")

    assert _run_directories(tmp_path) == [shard / "seed-0", shard / "seed-0-run-02"]


def test_merge_does_not_treat_its_own_output_as_a_source_run(tmp_path):
    source = tmp_path / "shard-00" / "experiment" / "runs" / "seed-0"
    _write_run(source)
    benchmark = tmp_path / "benchmark"
    _write_run(benchmark)

    assert _run_directories(tmp_path, exclude=benchmark) == [source]


def test_final_pof_contains_metadata_for_each_observed_run(tmp_path):
    observations = [
        {
            "method": method,
            "run_id": f"run-{candidate}",
            "budget_id": "budget-1",
            "instance_id": "instance-1",
            "candidate_id": candidate,
            "evaluator_moea_id": "nsga2",
            "evaluation_configuration_id": "configuration-1",
            "repetition": 0,
            "population_size": 4,
            "front": [[1.0, 2.0], [2.0, 1.0]],
        }
        for method, candidate in (("ge", "ge-best"), ("cx", "cx"), ("pmx", "pmx"))
    ]
    source = tmp_path / "shard-00" / "experiment" / "runs" / "seed-0"
    source.mkdir(parents=True)
    output = tmp_path / "merged"
    ledger = tmp_path / "audit" / "pof-sources.jsonl"
    ledger.parent.mkdir()

    written, counts = _write_run_pofs(
        observations,
        output,
        {item["run_id"]: source for item in observations},
        tmp_path,
        ledger,
    )

    assert written == 3
    assert counts["candidate"] == {"ge-best": 1, "cx": 1, "pmx": 1}
    assert len(ledger.read_text().splitlines()) == 3
    pof = next((output / "results").rglob("*.pof"))
    metadata = pof_metadata(pof.read_bytes())
    assert metadata is not None
    assert (metadata.candidate_id, metadata.moea, metadata.frame_id) == (
        "ge-best",
        "nsga2",
        "ge_vs_classics",
    )


def test_final_pof_uses_configured_population_size(tmp_path):
    observations = [
        {
            "method": method,
            "run_id": f"run-{candidate}",
            "budget_id": "budget-1",
            "instance_id": "instance-1",
            "candidate_id": candidate,
            "evaluator_moea_id": "rvea",
            "evaluation_configuration_id": "configuration-1",
            "repetition": 0,
            "population_size": 4,
            "front": [[1.0, 2.0], [2.0, 1.0]],
        }
        for method, candidate in (("ge", "ge"), ("cx", "cx"), ("pmx", "pmx"))
    ]
    source = tmp_path / "shard-00" / "experiment" / "runs" / "seed-0"
    source.mkdir(parents=True)
    output = tmp_path / "merged"
    ledger = tmp_path / "audit" / "pof-sources.jsonl"
    ledger.parent.mkdir()

    _write_run_pofs(
        observations,
        output,
        {item["run_id"]: source for item in observations},
        tmp_path,
        ledger,
        {"configuration-1": 105},
    )

    metadata = pof_metadata(next((output / "results").rglob("*.pof")).read_bytes())
    assert metadata is not None
    assert metadata.population_size == 105


def test_merge_keeps_original_result_when_a_complete_cell_was_rerun(tmp_path):
    saved_runs = []
    for name, front in (("original", [[1.0, 2.0]]), ("rerun", [[2.0, 1.0]])):
        run = tmp_path / name / "experiment" / "runs" / "seed-0"
        raw = run / "raw" / "final-observations.json"
        raw.parent.mkdir(parents=True)
        observation = FinalObservation(
            candidate_id="ge",
            method="ge",
            instance_id="instance-1",
            instance_sha256="a" * 64,
            dataset_split="test",
            repetition=0,
            run_id="stable-cell-id",
            seed=0,
            evaluator_moea_id="moead",
            budget_id="b1",
            requested_generations=1,
            objective_evaluations=4,
            completed_generations=1,
            population_size=4,
            front=np.asarray(front),
            initial_population=np.asarray([[0, 1, 2, 3]]),
            initial_objectives=np.asarray([[4.0, 5.0]]),
            evaluation_configuration_id="eval-1",
            operator_artifact_id="artifact-1",
            generator_moea_id="moead",
            representative="Best",
            mutation_id="none",
            crossover_probability=1.0,
            mutation_probability=0.0,
        )
        raw.write_bytes(json.dumps(raw_observations_payload((observation,))).encode())
        saved_runs.append(run)
    os.utime(saved_runs[0], ns=(1_000_000_000, 1_000_000_000))

    merged, _, duplicates = _merge_observations(saved_runs)

    assert merged["observations"][0]["front"] == [[1.0, 2.0]]
    assert len(duplicates) == 1
    assert len(duplicates[0]["ignored_sources"]) == 1


def test_merge_run_count_excludes_a_cell_missing_one_budget():
    expected = {
        ("ge", "instance-1", "moead", 0, "b1"),
        ("ge", "instance-1", "moead", 0, "b2"),
        ("cx", "instance-1", "rvea", 0, "b1"),
        ("cx", "instance-1", "rvea", 0, "b2"),
    }
    actual = expected - {("cx", "instance-1", "rvea", 0, "b2")}

    assert _completed_run_count(actual, expected) == 1
    partial, missing = _run_coverage(actual, expected)
    assert len(partial) == 1
    assert missing == []
