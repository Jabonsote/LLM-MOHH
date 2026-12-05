"""Opt-in real test-set smoke for all four final-evaluation frames."""

import json
import os
from pathlib import Path

import numpy as np
import pytest

from tests.integration.smoke_configuration import selected_test_instances
from tests.integration.smoke_final import run_final_smoke


@pytest.mark.skipif(not os.getenv("MOHH_OLLAMA_MODEL"), reason="local model opt-in")
def test_final_evaluation_runs_all_frames_on_two_real_kc_test_instances(tmp_path):
    result = run_final_smoke(
        os.environ["MOHH_OLLAMA_MODEL"], tmp_path / "experiment-store"
    )

    assert result["dataset_split"] == "test"
    assert len(result["instances"]) == 2
    assert result["candidate_runs"] == 32
    assert set(result["frame_ids"]) == {
        "ge_vs_classics",
        "llamea_vs_classics",
        "llamea_vs_ge",
        "all",
    }
    assert len(result["frame_snapshot_ids"]) == 12
    assert result["budget_observations"] == 96
    assert result["budget_ids"] == [
        "nominal-evaluations-16",
        "nominal-evaluations-24",
        "nominal-evaluations-8",
    ]
    run_directory = Path(result["run_directory"])
    timings = json.loads((run_directory / "resources/phase-timings.json").read_text())
    assert set(timings["kc_parse_ns"]) == set(result["instances"])
    assert timings["training_stage_ns"]["ge_search_and_evaluation"] >= 0
    assert timings["training_stage_ns"]["llamea_iteration_end_to_end"] >= 0
    raw = json.loads((run_directory / "raw/final-observations.json").read_text())
    assert raw["schema"] == "final-observations-8"
    assert {item["requested_evaluations"] for item in raw["observations"]} == {
        8,
        16,
        24,
    }
    assert all(
        item["checkpoint_generation"] in {1, 2, 3} for item in raw["observations"]
    )
    evaluations_by_run = {}
    for item in raw["observations"]:
        evaluations_by_run[item["run_id"]] = max(
            item["objective_evaluations"],
            evaluations_by_run.get(item["run_id"], 0),
        )
    assert result["objective_evaluations"] == sum(evaluations_by_run.values())
    assert all(
        np.issubdtype(
            raw["initial_arrays"][row["initial_population_sha256"]]["dtype"], np.integer
        )
        for row in raw["observations"]
    )
    assert all(row["adapter_setup_ns"] >= 0 for row in raw["observations"])
    assert all(row["pymoo_run_ns"] >= 0 for row in raw["observations"])
    paired_populations = {}
    for row in raw["observations"]:
        pair_id = (row["instance_id"], row["repetition"])
        paired_populations.setdefault(pair_id, set()).add(
            row["initial_population_sha256"]
        )
    assert all(len(populations) == 1 for populations in paired_populations.values())
    frame_paths = list((run_directory / "results").glob("final-frame-*.json"))
    assert len(frame_paths) == 12
    for path in frame_paths:
        frame = json.loads(path.read_text())
        assert frame["evaluator_moea_ids"] == ["moead", "nsga2"]


def test_final_smoke_rejects_a_directory_outside_the_reserved_test_split(tmp_path):
    with pytest.raises(ValueError, match="held-out test split"):
        selected_test_instances(tmp_path)
