"""Graceful handling of invalid per-instance final normalization scales."""

from dataclasses import replace
from hashlib import sha256

import numpy as np

from mohh.evaluation.final import evaluate_final_frame
from mohh.evaluation.final_observation import FinalObservation
from mohh.experiments.final_artifact_payloads import final_frame_payload


def _observations() -> tuple[FinalObservation, ...]:
    observations = []
    for candidate, method, offset in (
        ("ge", "ge", 0.0),
        ("llm", "llamea", 1.0),
        ("cx", "cx", 2.0),
        ("pmx", "pmx", 3.0),
    ):
        for instance_id, front in (
            ("valid-instance", [[offset, 4.0 - offset]]),
            ("degenerate-instance", [[offset, 1.0]]),
        ):
            observations.append(
                FinalObservation(
                    candidate_id=candidate,
                    method=method,
                    instance_id=instance_id,
                    instance_sha256=sha256(instance_id.encode()).hexdigest(),
                    dataset_split="synthetic",
                    repetition=0,
                    run_id=f"{candidate}-{instance_id}",
                    seed=17,
                    evaluator_moea_id="moead",
                    budget_id="small",
                    requested_generations=2,
                    objective_evaluations=8,
                    completed_generations=2,
                    population_size=4,
                    front=np.asarray(front, dtype=np.float64),
                )
            )
    return tuple(observations)


def test_degenerate_instance_does_not_abort_valid_instance_results():
    observations = _observations()

    result = evaluate_final_frame(observations, "all")

    assert result.observations == observations
    assert result.instance_diagnostics == {
        "degenerate-instance": "invalid_zero_width_scale: objective_indices=[0, 1]"
    }
    assert set(result.instance_bounds) == {"valid-instance"}
    assert set(result.consolidated_fronts) == {"valid-instance"}
    assert set(result.normalized_consolidated_fronts) == {"valid-instance"}
    assert len(result.scores) == 4
    assert {score.instance_id for score in result.scores} == {"valid-instance"}
    assert len(result.median_fronts) == 4
    assert {front.instance_id for front in result.median_fronts} == {"valid-instance"}
    assert all(np.isfinite(score.hypervolume) for score in result.scores)


def test_degenerate_instance_diagnostic_is_persisted_without_losing_raw_data():
    observations = _observations()
    result = evaluate_final_frame(observations, "all")

    payload = final_frame_payload(result, "raw-observations-hash")

    assert payload["schema"] == "final-frame-result-3"
    assert payload["instance_diagnostics"] == {
        "degenerate-instance": "invalid_zero_width_scale: objective_indices=[0, 1]"
    }
    assert set(payload["consolidated_fronts"]) == {"valid-instance"}
    assert len(payload["scores"]) == 4
    assert payload["reference_point"] == [1.1, 1.1]


def test_all_degenerate_instances_produce_diagnostic_artifact():
    observations = tuple(
        replace(item, front=np.asarray([[1.0, 1.0]])) for item in _observations()
    )

    result = evaluate_final_frame(observations, "all")
    payload = final_frame_payload(result, "raw-observations-hash")

    assert not result.instance_bounds
    assert not result.consolidated_fronts
    assert not result.normalized_consolidated_fronts
    assert not result.scores
    assert not result.median_fronts
    assert set(result.instance_diagnostics) == {
        "valid-instance",
        "degenerate-instance",
    }
    assert payload["reference_point"] == [1.1, 1.1]
