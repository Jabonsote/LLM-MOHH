"""Small full-stack test of the configured final-evaluation application use case."""

import json
import shutil
from dataclasses import replace
from pathlib import Path

import pytest

import mohh.experiments._configured_final_publication as final_publication
from mohh.data.datasets import build_manifest
from mohh.experiments.configured_final_evaluation import (
    run_configured_final_evaluation,
)
from mohh.experiments.final_frame_reader import verify_final_frame_artifact
from mohh.experiments.final_observation_reader import read_final_observations
from mohh.experiments.final_operator_resolver import build_final_operator_resolver
from mohh.experiments.final_plan_reader import read_final_evaluation_plan
from mohh.experiments.final_run_config import parse_final_run_config
from mohh.experiments.final_run_resume import load_partial_final_run
from mohh.experiments.final_run_setup import execution_id, resolve_final_design
from mohh.experiments.store import ExperimentRun, ExperimentStore
from mohh.infrastructure.ge_permutation_artifact import GEPermutationArtifact
from mohh.moea.checkpoints import MoeaCheckpoint
from mohh.moea.moead_contract import MoeadContractAdapter
from mohh.moea.pymoo_adapter import PymooMoeaAdapter
from mohh.operators.permutation import cycle_pair, ordered_pair, pmx_pair


def test_configured_final_run_executes_declared_matrix_and_persists_replay(tmp_path):
    config, operators = _configured_final_setup(tmp_path)
    result = run_configured_final_evaluation(
        config,
        tmp_path / "results",
        operator_resolver=lambda candidate: operators[candidate.operator_id],
    )

    assert len(result.observations) == 16
    assert len(result.frame_artifacts) == 8
    assert len({item.run_id for item in result.observations}) == 8
    assert len({item.initial_population_group_id for item in result.observations}) == 1
    progress = result.run.directory / "evaluation-progress.jsonl"
    events_by_cell = {}
    for line in progress.read_text(encoding="utf-8").splitlines():
        event = json.loads(line)
        key = (
            event["candidate_id"],
            event["evaluator_id"],
            event["instance_id"],
            event["repetition"],
        )
        events_by_cell.setdefault(key, []).append(event["status"])
    assert len(events_by_cell) == 8
    assert all(
        statuses == ["started", "completed", "persisted"]
        for statuses in events_by_cell.values()
    )
    assert result.run.verify()
    with pytest.raises(ValueError, match="only a partial"):
        load_partial_final_run(result.run.directory)
    execution_events = sorted(
        (result.run.directory / "events").glob("final-execution-*.json")
    )
    assert len(execution_events) == 8
    execution = json.loads(execution_events[0].read_text(encoding="utf-8"))
    assert execution["schema"] == "moea-execution-evidence-1"
    assert [item["status"] for item in execution["checkpoints"]] == [
        "captured",
        "captured",
    ]
    assert execution["checkpoints"][0]["front"]["shape"][1] == 2
    provenance = json.loads(
        (result.run.directory.parent.parent / "provenance.json").read_text(
            encoding="utf-8"
        )
    )
    assert provenance["software"]["source_commit"]
    assert type(provenance["software"]["dirty_tree"]) is bool
    assert provenance["software"]["dependencies"]["pymoo"]
    raw = result.run.directory / "raw" / "final-observations.json"
    plan_path = result.run.directory / "raw" / "final-evaluation-plan.json"
    observations = read_final_observations(raw)
    plan = read_final_evaluation_plan(plan_path)
    assert len(observations) == len(plan.expected_cells)
    frame = result.run.directory / str(result.frame_artifacts[0]["path"])
    assert verify_final_frame_artifact(frame, raw)


def test_configured_final_run_uses_process_workers_for_artifact_resolver(tmp_path):
    config, _ = _configured_final_setup(tmp_path)
    artifact = GEPermutationArtifact.create(("cx", "pmx"))
    operator_root = tmp_path / "operators"
    operator_root.mkdir()
    (operator_root / f"{artifact.artifact_sha256}.json").write_text(
        json.dumps(artifact.to_payload()), encoding="utf-8"
    )
    candidates = (
        replace(config.candidates[0], operator_artifact_id=artifact.artifact_sha256),
        *config.candidates[2:],
    )
    config = replace(config, candidates=candidates, workers=2)
    resolver = build_final_operator_resolver(
        config.candidates, artifact_roots=(tmp_path,)
    )

    result = run_configured_final_evaluation(
        config,
        tmp_path / "process-results",
        operator_resolver=resolver,
    )

    assert result.status == "completed"
    assert len(result.observations) == 12


def test_shard_publication_does_not_build_benchmark_before_merge(tmp_path, monkeypatch):
    config, operators = _configured_final_setup(tmp_path)

    def unexpected_benchmark(*args, **kwargs):
        raise AssertionError("benchmark must be published after shard merge")

    monkeypatch.setenv("MOHH_FINAL_SKIP_BENCHMARK", "1")
    monkeypatch.setattr(
        final_publication, "_publish_benchmark_report", unexpected_benchmark
    )

    result = run_configured_final_evaluation(
        config,
        tmp_path / "shard-results",
        operator_resolver=lambda candidate: operators[candidate.operator_id],
    )

    assert result.status == "completed"
    assert result.observations
    assert not tuple((result.run.directory / "results").glob("final-frame-*.json"))
    assert (result.run.directory / "raw" / "final-observations.json").is_file()
    assert (result.run.directory / "raw" / "final-evaluation-plan.json").is_file()
    status = sorted(result.run.directory.glob("status-*.json"))[-1]
    assert json.loads(status.read_text())["status"] == "completed"


def test_failed_cell_stops_dispatch_and_preserves_the_error(tmp_path, monkeypatch):
    config, operators = _configured_final_setup(tmp_path)

    def fail_to_solve(self, problem, seed):
        raise RuntimeError("solver failed")

    monkeypatch.setattr(PymooMoeaAdapter, "run", fail_to_solve)
    with pytest.raises(RuntimeError, match="solver failed"):
        run_configured_final_evaluation(
            config,
            tmp_path / "results",
            operator_resolver=lambda candidate: operators[candidate.operator_id],
        )
    path = next((tmp_path / "results").rglob("evaluation-progress.jsonl"))
    events = [json.loads(line) for line in path.read_text().splitlines()]
    assert [event["status"] for event in events] == ["started", "failed"]
    assert events[-1]["error"] == "RuntimeError"
    assert not list((path.parent / "events").glob("final-observations-*.json"))
    assert "FAILED" in (tmp_path / "results/progress.txt").read_text()


@pytest.mark.parametrize("queue", [False, True])
def test_shard_resume_keeps_original_cell_ordinals(tmp_path, monkeypatch, queue):
    config, operators = _configured_final_setup(tmp_path)
    design = resolve_final_design(config)
    cells = [
        (candidate.candidate_id, evaluator.configuration_id, "kc-small", 0, 7)
        for candidate in config.candidates
        for evaluator in design.evaluators
    ]
    completed = tmp_path / "completed.txt"
    completed.write_text(execution_id(*cells[1]) + "\n", encoding="ascii")
    monkeypatch.setenv("MOHH_FINAL_COMPLETED_CELL_IDS", str(completed))
    monkeypatch.setenv("MOHH_FINAL_SKIP_BENCHMARK", "1")
    monkeypatch.setenv("MOHH_FINAL_CELL_SHARD_INDEX", "1")
    monkeypatch.setenv("MOHH_FINAL_CELL_SHARD_COUNT", "2")
    if queue:
        claims = tmp_path / "claims"
        (claims / "4").mkdir(parents=True)
        monkeypatch.setenv("MOHH_FINAL_CELL_QUEUE", str(claims))
        expected = [0, 2, 3, 5, 6, 7]
    else:
        monkeypatch.delenv("MOHH_FINAL_CELL_QUEUE", raising=False)
        expected = [3, 5, 7]

    result = run_configured_final_evaluation(
        config,
        tmp_path / "results",
        operator_resolver=lambda candidate: operators[candidate.operator_id],
    )

    assert [item.run_id for item in result.observations] == [
        execution_id(*cells[i]) for i in expected for _ in config.budgets
    ]
    if queue:
        assert {int(p.name) for p in claims.iterdir()} == {*expected, 4}


def test_partial_final_run_reuses_complete_cells_and_records_each_attempt(
    tmp_path, monkeypatch
):
    config, operators = _configured_final_setup(tmp_path)
    original_run = PymooMoeaAdapter.run
    run_count = 0

    def run_with_one_missing_checkpoint(self, problem, seed):
        nonlocal run_count
        result = original_run(self, problem, seed)
        run_count += 1
        if run_count != 1:
            return result
        first = result.checkpoints[0]
        missing_checkpoint = MoeaCheckpoint(
            first.requested_evaluations, None, None, None, None, None, None
        )
        return replace(
            result, checkpoints=(missing_checkpoint, *result.checkpoints[1:])
        )

    monkeypatch.setattr(PymooMoeaAdapter, "run", run_with_one_missing_checkpoint)
    partial = run_configured_final_evaluation(
        config,
        tmp_path / "partial-results",
        operator_resolver=lambda candidate: operators[candidate.operator_id],
    )

    assert run_count == 4
    assert partial.status == "partial"
    assert len(partial.missing_checkpoints) == 1
    assert partial.missing_checkpoints[0]["candidate_id"] == "candidate-ge"
    assert partial.missing_checkpoints[0]["budget_id"] == "initial"
    assert len(partial.observations) == 15
    assert (
        len(tuple((partial.run.directory / "events").glob("final-execution-*.json")))
        == 8
    )
    assert not tuple((partial.run.directory / "results").glob("final-frame-*.json"))
    assert partial.run.verify()

    legacy_partial = _legacy_partial_run(partial.run, tmp_path / "legacy-results")
    resume_state = load_partial_final_run(legacy_partial.directory)
    assert len(resume_state.history.completed_cell_keys) == 7
    assert len(resume_state.history.next_attempt_numbers) == 1
    with pytest.raises(ValueError, match="output root"):
        run_configured_final_evaluation(
            resume_state.config,
            legacy_partial.directory,
            operator_resolver=lambda candidate: operators[candidate.operator_id],
            resume_state=resume_state,
        )
    assert partial.run.verify()

    run_count = 0
    partial_again = run_configured_final_evaluation(
        resume_state.config,
        tmp_path / "partial-again-results",
        operator_resolver=lambda candidate: operators[candidate.operator_id],
        resume_state=resume_state,
    )
    assert partial_again.status == "partial"
    assert run_count == 1
    assert (
        len(
            tuple(
                (partial_again.run.directory / "events").glob("final-execution-*.json")
            )
        )
        == 9
    )
    retry_state = load_partial_final_run(partial_again.run.directory)
    assert len(retry_state.history.next_attempt_numbers) == 1
    assert set(retry_state.history.next_attempt_numbers.values()) == {3}

    monkeypatch.setattr(PymooMoeaAdapter, "run", original_run)
    resumed_runs = 0

    def count_resumed_run(self, problem, seed):
        nonlocal resumed_runs
        resumed_runs += 1
        return original_run(self, problem, seed)

    monkeypatch.setattr(PymooMoeaAdapter, "run", count_resumed_run)
    resumed = run_configured_final_evaluation(
        retry_state.config,
        tmp_path / "resumed-results",
        operator_resolver=lambda candidate: operators[candidate.operator_id],
        resume_state=retry_state,
    )

    assert resumed.status == "completed"
    assert resumed_runs == 1
    assert len(resumed.observations) == 16
    assert len(resumed.frame_artifacts) == 8
    assert resumed.run.verify()
    resumed_events = tuple(
        (resumed.run.directory / "events").glob("final-execution-*.json")
    )
    assert len(resumed_events) == 10
    assert any("attempt-0003" in path.name for path in resumed_events)
    lineage = json.loads(
        (resumed.run.directory / "events/resume-lineage.json").read_text(
            encoding="utf-8"
        )
    )
    assert lineage["source_run_id"] == partial_again.run.run_id
    assert lineage["reused_cell_count"] == 7
    assert lineage["retried_cell_count"] == 1
    assert partial.run.verify()


def test_empty_partial_run_loads_and_corrupted_evidence_is_rejected(
    tmp_path, monkeypatch
):
    config, operators = _configured_final_setup(tmp_path)
    original_pymoo_run = PymooMoeaAdapter.run
    original_moead_run = MoeadContractAdapter.run

    def remove_checkpoints(result):
        missing = tuple(
            MoeaCheckpoint(
                item.requested_evaluations, None, None, None, None, None, None
            )
            for item in result.checkpoints
        )
        return replace(result, checkpoints=missing)

    def run_pymoo_without_checkpoints(self, problem, seed):
        return remove_checkpoints(original_pymoo_run(self, problem, seed))

    def run_moead_without_checkpoints(self, problem, seed):
        return remove_checkpoints(original_moead_run(self, problem, seed))

    monkeypatch.setattr(PymooMoeaAdapter, "run", run_pymoo_without_checkpoints)
    monkeypatch.setattr(MoeadContractAdapter, "run", run_moead_without_checkpoints)
    partial = run_configured_final_evaluation(
        config,
        tmp_path / "empty-partial-results",
        operator_resolver=lambda candidate: operators[candidate.operator_id],
    )

    assert partial.status == "partial"
    assert partial.observations == ()
    state = load_partial_final_run(partial.run.directory)
    assert state.history.completed_cell_keys == frozenset()
    assert len(state.history.next_attempt_numbers) == 8

    corrupted_experiment = tmp_path / "corrupted" / partial.run.experiment_id
    shutil.copytree(partial.run.directory.parent.parent, corrupted_experiment)
    corrupted_run = corrupted_experiment / "runs" / partial.run.run_id
    (corrupted_run / "raw/final-observations.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="integrity check failed"):
        load_partial_final_run(corrupted_run)


def _configured_final_setup(tmp_path):
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    instance_path = dataset / "KC-small.txt"
    instance_path.write_text(
        "facilities: 3 objectives: 2\n"
        "0 1 2\n1 0 1\n2 1 0\n"
        "k=0\n0 2 1\n2 0 1\n1 1 0\n"
        "k=1\n0 1 3\n1 0 2\n3 2 0\n",
        encoding="utf-8",
    )
    manifest = build_manifest(
        dataset,
        [{"id": "kc-small", "path": instance_path.name, "split": "synthetic"}],
    )
    manifest_path = dataset / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    config = parse_final_run_config(
        {
            "dataset_root": str(dataset),
            "manifest_path": "manifest.json",
            "dataset_split": "synthetic",
            "instance_ids": ["kc-small"],
            "candidates": [
                _candidate("ge", "ge-op"),
                _candidate("llamea", "llm-op"),
                _candidate("cx", "cx"),
                _candidate("pmx", "pmx"),
            ],
            "evaluators": [
                {
                    "evaluator_moea_id": "nsga2",
                    "parameters": {"population_size": 4, "generations": 2},
                    "mutation_id": "none",
                    "mutation_probability": 0,
                    "crossover_probability": 1.0,
                },
                {
                    "evaluator_moea_id": "moead",
                    "parameters": {
                        "partitions": 3,
                        "neighbors": 2,
                        "generations": 2,
                    },
                    "mutation_id": "none",
                    "mutation_probability": 0,
                    "crossover_probability": 1.0,
                },
            ],
            "repetitions": [{"repetition": 0, "seed": 7}],
            "budgets": [
                {"budget_id": "initial", "evaluations": 4},
                {"budget_id": "generation-2", "evaluations": 8},
            ],
            "sampling_configuration_id": "permutation-random-unique-v1",
            "paired_initial_population": True,
            "workers": 1,
            "provenance": {"source_commit": "test"},
        }
    )

    operators = {
        "ge-op": cycle_pair,
        "llm-op": ordered_pair,
        "cx": cycle_pair,
        "pmx": pmx_pair,
    }
    return config, operators


def _legacy_partial_run(source: ExperimentRun, output_root) -> ExperimentRun:
    experiment_root = source.directory.parent.parent
    configuration = json.loads(
        (experiment_root / "configuration.json").read_text(encoding="utf-8")
    )
    provenance = json.loads(
        (experiment_root / "provenance.json").read_text(encoding="utf-8")
    )
    original_statuses = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(source.directory.glob("status-*.json"))
    ]
    legacy = ExperimentStore(output_root).create_run(
        configuration, provenance, original_statuses[0]["details"]["seed"]
    )
    for record in source.verify():
        relative = record["path"]
        content = (source.directory / relative).read_bytes()
        name = Path(relative).name
        if record["category"] == "events" and name.startswith("final-execution-"):
            payload = json.loads(content)
            payload["identity"].pop("attempt_number", None)
            name = f"final-execution-{payload['run_id']}.json"
            content = (json.dumps(payload, sort_keys=True, indent=2) + "\n").encode()
        legacy.write_artifact(record["category"], name, content)
    latest = original_statuses[-1]["details"]
    legacy.publish_status("running", {"plan_id": latest["plan_id"]})
    legacy.publish_status("partial", latest)
    return legacy


def _candidate(method, operator_id):
    return {
        "candidate_id": f"candidate-{method}",
        "method": method,
        "operator_id": operator_id,
        "operator_artifact_id": f"artifact-{method}",
        "generator_moea_id": "moead" if method == "ge" else None,
        "generator_model_id": "local-test-model" if method == "llamea" else None,
        "representative": "Best" if method == "ge" else None,
    }
