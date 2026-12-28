import json

from mohh.experiments.final_run_setup import execution_id
from scripts.analysis.final_completed_cell_ids import completed_cell_ids


def test_completed_ids_require_every_budget(tmp_path):
    config = {
        "candidates": [{"candidate_id": "ge"}],
        "evaluators": [{"evaluator_moea_id": "nsga2"}],
        "instance_ids": ["instance-1"],
        "repetitions": [
            {"repetition": 0, "seed": 0},
            {"repetition": 1, "seed": 1},
        ],
        "budgets": [{"budget_id": "b1"}, {"budget_id": "b2"}],
    }
    config_path = tmp_path / "final.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    resolved = {
        **config,
        "evaluators": [
            {
                "evaluator_moea_id": "nsga2",
                "evaluation_configuration_id": "eval-1",
            }
        ],
    }
    run = tmp_path / "shard-0" / "experiment" / "runs" / "seed-0"
    (run.parent.parent).mkdir(parents=True)
    (run.parent.parent / "configuration.json").write_text(
        json.dumps(resolved), encoding="utf-8"
    )
    events = run / "events"
    events.mkdir(parents=True)
    complete_id = execution_id("ge", "eval-1", "instance-1", 0, 0)
    partial_id = execution_id("ge", "eval-1", "instance-1", 1, 1)
    for run_id, budgets in ((complete_id, ("b1", "b2")), (partial_id, ("b1",))):
        payload = {
            "schema": "final-observations-8",
            "initial_arrays": {},
            "observations": [
                {
                    "run_id": run_id,
                    "budget_id": budget,
                }
                for budget in budgets
            ],
        }
        (events / f"final-observations-{run_id}-attempt-0001.json").write_text(
            json.dumps(payload), encoding="utf-8"
        )

    completed, expected = completed_cell_ids(config_path, tmp_path)

    assert completed == {complete_id}
    assert expected == 2
