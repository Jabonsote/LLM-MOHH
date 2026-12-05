"""Small full-stack test of the configured final-evaluation application use case."""

import json

from mohh.datasets import build_manifest
from mohh.experiments.configured_final_evaluation import (
    run_configured_final_evaluation,
)
from mohh.experiments.final_frame_reader import verify_final_frame_artifact
from mohh.experiments.final_observation_reader import read_final_observations
from mohh.experiments.final_plan_reader import read_final_evaluation_plan
from mohh.experiments.final_run_config import parse_final_run_config
from mohh.operators.permutation import cycle_pair, ordered_pair, pmx_pair


def test_configured_final_run_executes_declared_matrix_and_persists_replay(
    tmp_path, monkeypatch
):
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
                    "crossover_probability": 0.9,
                },
                {
                    "evaluator_moea_id": "moead",
                    "parameters": {
                        "partitions": 3,
                        "neighbors": 2,
                        "generations": 2,
                    },
                    "mutation_id": "swap",
                    "mutation_probability": 0.1,
                    "crossover_probability": 1,
                },
            ],
            "repetitions": [{"repetition": 0, "seed": 7}],
            "budgets": [
                {"budget_id": "initial", "evaluations": 4},
                {"budget_id": "generation-2", "evaluations": 8},
            ],
            "sampling_configuration_id": "permutation-random-unique-v1",
            "paired_initial_population": True,
            "provenance": {"source_commit": "test"},
        }
    )

    operators = {
        "ge-op": cycle_pair,
        "llm-op": ordered_pair,
        "cx": cycle_pair,
        "pmx": pmx_pair,
    }
    result = run_configured_final_evaluation(
        config,
        tmp_path / "results",
        operator_resolver=operators.__getitem__,
    )

    assert len(result.observations) == 16
    assert len(result.frame_artifacts) == 8
    assert len({item.run_id for item in result.observations}) == 8
    assert len({item.initial_population_group_id for item in result.observations}) == 1
    assert result.run.verify()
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
    assert provenance["software"]["dirty_tree"] is True
    assert provenance["software"]["dependencies"]["pymoo"]
    raw = result.run.directory / "raw" / "final-observations.json"
    plan_path = result.run.directory / "raw" / "final-evaluation-plan.json"
    observations = read_final_observations(raw)
    plan = read_final_evaluation_plan(plan_path)
    assert len(observations) == len(plan.expected_cells)
    frame_name = str(result.frame_artifacts[0]["path"]).split("/")[-1]
    frame = result.run.directory / "results" / frame_name
    assert verify_final_frame_artifact(frame, raw)

    from mohh.experiments.final_run_execution import FinalCellBatch

    missing = ({"candidate_id": "candidate-ge", "budget_id": "late"},)
    monkeypatch.setattr(
        "mohh.experiments.configured_final_evaluation.evaluate_final_cells",
        lambda *_args: FinalCellBatch((), missing),
    )
    partial = run_configured_final_evaluation(
        config,
        tmp_path / "partial-results",
        operator_resolver=operators.__getitem__,
    )

    assert partial.status == "partial"
    assert partial.missing_checkpoints == missing
    statuses = [
        json.loads(path.read_text())
        for path in sorted(partial.run.directory.glob("status-*.json"))
    ]
    assert statuses[-1]["status"] == "partial"
    assert (partial.run.directory / "raw/final-observations.json").is_file()
    assert not tuple((partial.run.directory / "results").glob("final-frame-*.json"))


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
