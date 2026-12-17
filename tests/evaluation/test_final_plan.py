"""Contracts for declared final evaluation matrices."""

from dataclasses import replace
from hashlib import sha256

import numpy as np
import pytest

from mohh.core.identity import config_id
from mohh.evaluation import (
    FinalEvaluationCell,
    FinalEvaluationPlan,
    FinalObservation,
    PlannedEvaluator,
    evaluate_final_budget_series,
    final_plan,
)
from mohh.experiments import (
    ExperimentStore,
    publish_final_evaluation_series,
    verify_final_frame_artifact,
)
from mohh.experiments.final_artifact_payloads import (
    final_frame_payload,
    final_plan_payload,
    json_bytes,
    raw_observations_payload,
)
from mohh.experiments.final_plan_reader import read_final_evaluation_plan


def _plan_inputs():
    evaluator = PlannedEvaluator(
        "moead",
        {
            "population_size": 4,
            "mutation_id": "none",
            "crossover_probability": 0.0,
            "mutation_probability": 0.0,
        },
    )
    methods = ("ge", "llamea", "cx", "pmx")
    cells = tuple(
        FinalEvaluationCell(
            candidate_id=f"candidate-{method}",
            method=method,
            evaluator_moea_id=evaluator.evaluator_moea_id,
            evaluation_configuration_id=evaluator.evaluation_configuration_id,
            instance_id="instance-1",
            repetition_id=repetition,
            budget_id=budget,
            operator_artifact_id=f"operator-{method}",
            generator_moea_id=("moead" if method in {"ge", "llamea"} else None),
            generator_model_id=("local-model" if method == "llamea" else None),
            representative=("Best" if method == "ge" else None),
            mutation_id="none",
            crossover_probability=1.0,
            mutation_probability=0.0,
        )
        for method in methods
        for repetition in range(2)
        for budget in ("budget-1", "budget-2")
    )
    plan = FinalEvaluationPlan(
        cells,
        (evaluator,),
        "test",
        {"instance-1": sha256(b"instance-1").hexdigest()},
    )
    observations = tuple(
        FinalObservation(
            candidate_id=cell.candidate_id,
            method=cell.method,
            instance_id=cell.instance_id,
            instance_sha256=plan.instance_sha256[cell.instance_id],
            dataset_split=plan.dataset_split,
            repetition=cell.repetition_id,
            run_id=f"{cell.method}-{cell.repetition_id}-{cell.budget_id}",
            seed=cell.repetition_id,
            evaluator_moea_id=cell.evaluator_moea_id,
            evaluation_configuration_id=cell.evaluation_configuration_id,
            operator_artifact_id=f"operator-{cell.method}",
            mutation_id="none",
            crossover_probability=1.0,
            mutation_probability=0.0,
            generator_moea_id=("moead" if cell.method in {"ge", "llamea"} else None),
            generator_model_id=("local-model" if cell.method == "llamea" else None),
            representative=("Best" if cell.method == "ge" else None),
            budget_id=cell.budget_id,
            requested_generations=1,
            objective_evaluations=4,
            completed_generations=1,
            population_size=4,
            front=np.asarray([[0.0, 2.0], [1.0, 1.0], [2.0, 0.0]]),
            initial_population=np.asarray(
                [[0, 1], [1, 0], [2, 3], [3, 2]], dtype=np.int64
            ),
            initial_objectives=np.asarray(
                [[0.0, 2.0], [1.0, 1.0], [2.0, 0.0], [1.5, 1.5]]
            ),
            initial_population_group_id=f"cohort-{cell.repetition_id}",
            sampling_configuration_id="fixed-v1",
            sampling_seed=cell.repetition_id,
        )
        for cell in cells
    )
    return plan, observations


def test_plan_evaluates_all_declared_budgets():
    plan, observations = _plan_inputs()

    results = evaluate_final_budget_series(observations, plan=plan)

    assert plan.budget_ids == ("budget-1", "budget-2")
    assert len(results) == 8
    assert {frame.plan_id for frame in results.values()} == {plan.plan_id}


def test_plan_identity_is_independent_of_cell_order():
    plan, _ = _plan_inputs()
    reordered = FinalEvaluationPlan(
        tuple(reversed(plan.expected_cells)),
        tuple(reversed(plan.evaluators)),
        plan.dataset_split,
        plan.instance_sha256,
    )

    assert reordered.plan_id == plan.plan_id


def test_plan_id_is_computed_once_per_plan(monkeypatch):
    plan, _ = _plan_inputs()
    calls = []
    original = final_plan.config_id

    def counting_config_id(value):
        calls.append(value)
        return original(value)

    monkeypatch.setattr(final_plan, "config_id", counting_config_id)
    identity = plan.plan_id
    calls_after_first_access = len(calls)

    assert plan.plan_id == identity
    assert calls_after_first_access > 0
    assert len(calls) == calls_after_first_access


def test_plan_copies_mutable_input_collections():
    plan, _ = _plan_inputs()
    cells = list(plan.expected_cells)
    evaluators = list(plan.evaluators)
    copied = FinalEvaluationPlan(
        cells, evaluators, plan.dataset_split, plan.instance_sha256
    )
    identity = copied.plan_id
    cells.clear()
    evaluators.clear()

    assert copied.plan_id == identity
    assert len(copied.expected_cells) == 16


def test_plan_rejects_missing_or_unbound_cells():
    plan, _ = _plan_inputs()

    with pytest.raises(ValueError, match="complete declared matrix"):
        FinalEvaluationPlan(
            plan.expected_cells[:-1],
            plan.evaluators,
            plan.dataset_split,
            plan.instance_sha256,
        )


def test_final_evaluation_cell_optional_identity_defaults_preserve_construction():
    cell = FinalEvaluationCell(
        "candidate", "ge", "moead", "config", "instance", 0, "budget"
    )

    assert cell.operator_artifact_id is None
    assert cell.generator_moea_id is None
    assert cell.generator_model_id is None
    assert cell.representative is None
    assert cell.mutation_id is None
    assert cell.crossover_probability is None
    assert cell.mutation_probability is None


@pytest.mark.parametrize(
    "field",
    [
        "operator_artifact_id",
        "generator_moea_id",
        "generator_model_id",
        "representative",
        "mutation_id",
        "crossover_probability",
        "mutation_probability",
    ],
)
@pytest.mark.parametrize("replacement_kind", ["missing", "changed"])
def test_plan_rejects_missing_or_changed_declared_identity(field, replacement_kind):
    plan, observations = _plan_inputs()
    synthetic_plan = FinalEvaluationPlan(
        plan.expected_cells, plan.evaluators, "synthetic", plan.instance_sha256
    )
    replacement = None if replacement_kind == "missing" else _changed_value(field)
    altered = tuple(
        replace(item, dataset_split="synthetic", **{field: replacement})
        for item in observations
        if item.budget_id == "budget-1"
    )

    with pytest.raises(ValueError, match="does not match plan cells"):
        synthetic_plan.validate_cells("all", "budget-1", altered)


def _changed_value(field):
    if field in {"crossover_probability", "mutation_probability"}:
        return 0.5
    if field == "representative":
        return None
    return "changed"


def test_plan_rejects_evaluator_configuration_mismatch():
    plan, _ = _plan_inputs()
    changed = replace(plan.expected_cells[0], evaluation_configuration_id="wrong")
    with pytest.raises(ValueError, match="evaluator settings"):
        FinalEvaluationPlan(
            (changed, *plan.expected_cells[1:]),
            plan.evaluators,
            plan.dataset_split,
            plan.instance_sha256,
        )


def test_plan_rejects_declared_evaluator_without_matrix_cells():
    plan, _ = _plan_inputs()
    unused = PlannedEvaluator("unused", {})

    with pytest.raises(ValueError, match="evaluator settings"):
        FinalEvaluationPlan(
            plan.expected_cells,
            (*plan.evaluators, unused),
            plan.dataset_split,
            plan.instance_sha256,
        )


def test_plan_rejects_observations_from_another_split_or_instance():
    plan, observations = _plan_inputs()

    with pytest.raises(ValueError, match="dataset split"):
        evaluate_final_budget_series(
            tuple(replace(item, dataset_split="synthetic") for item in observations),
            plan=plan,
        )


def test_plan_rejects_unknown_frame_and_missing_expected_cells():
    plan, observations = _plan_inputs()
    with pytest.raises(ValueError, match="unknown final comparison frame"):
        plan.validate_cells("unknown", "budget-1", observations)
    with pytest.raises(ValueError, match="does not match plan cells"):
        plan.validate_cells(
            "all",
            "budget-1",
            tuple(item for item in observations if item.budget_id == "budget-1")[:-1],
        )

    with pytest.raises(ValueError, match="instance content"):
        evaluate_final_budget_series(
            tuple(replace(item, instance_sha256="0" * 64) for item in observations),
            plan=plan,
        )


def test_planned_evaluator_configuration_id_is_content_addressed():
    left = PlannedEvaluator("moead", {"population_size": 4})
    right = PlannedEvaluator("moead", {"population_size": 8})

    assert left.evaluation_configuration_id == config_id({"population_size": 4})
    assert left.evaluation_configuration_id != right.evaluation_configuration_id


def test_planned_evaluator_rejects_secrets_in_persisted_settings():
    with pytest.raises(ValueError, match="must not contain secrets"):
        PlannedEvaluator("moead", {"provider": {"api_key": "private"}})


def test_planned_evaluator_rejects_empty_id_and_returns_settings_copy():
    with pytest.raises(ValueError, match="ID must be nonempty"):
        PlannedEvaluator("", {})

    evaluator = PlannedEvaluator("moead", {"population_size": 4})
    exposed = evaluator.resolved_settings
    exposed["population_size"] = 99

    assert evaluator.resolved_settings == {"population_size": 4}
    evaluator.validate()


def test_plan_rejects_duplicate_cells_invalid_hash_and_unknown_method():
    plan, _ = _plan_inputs()
    with pytest.raises(ValueError, match="must be unique"):
        FinalEvaluationPlan(
            (*plan.expected_cells, plan.expected_cells[0]),
            plan.evaluators,
            plan.dataset_split,
            plan.instance_sha256,
        )

    with pytest.raises(ValueError, match="SHA-256"):
        FinalEvaluationPlan(
            plan.expected_cells,
            plan.evaluators,
            plan.dataset_split,
            {"instance-1": "invalid"},
        )

    invalid_cell = replace(plan.expected_cells[0], method="other")
    with pytest.raises(ValueError, match="invalid expected cell"):
        FinalEvaluationPlan(
            (invalid_cell, *plan.expected_cells[1:]),
            plan.evaluators,
            plan.dataset_split,
            plan.instance_sha256,
        )


def test_plan_reader_rejects_bad_json_schema_and_malformed_payload():
    with pytest.raises(ValueError, match="invalid final evaluation plan JSON"):
        read_final_evaluation_plan(b"{")
    with pytest.raises(ValueError, match="unsupported"):
        read_final_evaluation_plan(json_bytes({"schema": "unknown"}))
    with pytest.raises(ValueError, match="malformed"):
        read_final_evaluation_plan(
            json_bytes({"schema": "final-evaluation-plan-1", "evaluators": []})
        )


def test_plan_id_rejects_modified_resolved_settings():
    plan, _ = _plan_inputs()
    object.__setattr__(plan.evaluators[0], "_resolved_settings", b"[]")

    with pytest.raises(ValueError, match="must be a JSON object"):
        _ = plan.plan_id


def test_plan_rejects_duplicate_candidate_identity_across_methods():
    plan, _ = _plan_inputs()
    cells = tuple(
        replace(cell, candidate_id="candidate-ge") if cell.method == "llamea" else cell
        for cell in plan.expected_cells
    )

    with pytest.raises(ValueError, match="identify one method"):
        FinalEvaluationPlan(cells, plan.evaluators, "test", plan.instance_sha256)


def test_offline_verifier_requires_plan_and_rejects_different_plan():
    plan, observations = _plan_inputs()
    frames = evaluate_final_budget_series(observations, plan=plan)
    frame = frames[("budget-1", "all")]
    raw_bytes = json_bytes(raw_observations_payload(observations))
    frame_bytes = json_bytes(final_frame_payload(frame, sha256(raw_bytes).hexdigest()))

    with pytest.raises(ValueError, match="plan artifact or plan object"):
        verify_final_frame_artifact(frame_bytes, raw_bytes)

    wrong_plan = FinalEvaluationPlan(
        plan.expected_cells,
        plan.evaluators,
        "synthetic",
        plan.instance_sha256,
    )
    with pytest.raises(ValueError, match="identity does not match"):
        verify_final_frame_artifact(frame_bytes, raw_bytes, plan=wrong_plan)


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("budget_id", "missing-budget", "no rows for budget"),
        ("frame_id", "unknown", "unknown final comparison frame"),
    ],
)
def test_offline_verifier_rejects_unknown_budget_and_frame(field, value, error):
    plan, observations = _plan_inputs()
    frame = evaluate_final_budget_series(observations, plan=plan)[("budget-1", "all")]
    raw_bytes = json_bytes(raw_observations_payload(observations))
    payload = final_frame_payload(frame, sha256(raw_bytes).hexdigest())
    payload[field] = value

    with pytest.raises(ValueError, match=error):
        verify_final_frame_artifact(json_bytes(payload), raw_bytes, plan=plan)


def test_plan_artifact_round_trips_and_verifies_published_frames(tmp_path):
    plan, observations = _plan_inputs()
    plan_bytes = json_bytes(final_plan_payload(plan))
    restored = read_final_evaluation_plan(plan_bytes)
    frames = evaluate_final_budget_series(observations, plan=plan)
    run = ExperimentStore(tmp_path).create_run(
        {"purpose": "test"}, {"source": "unit"}, seed=1
    )

    artifacts = publish_final_evaluation_series(
        run, observations, frames, plan=restored
    )

    assert len(artifacts) == 8
    assert (run.directory / "raw" / "final-evaluation-plan.json").read_bytes()
    frame_path = next((run.directory / "results").rglob("final-frame-all-*.json"))
    verified = verify_final_frame_artifact(
        frame_path, run.directory / "raw" / "final-observations.json"
    )
    assert verified.plan_id == plan.plan_id


def test_plan_reader_rejects_tampered_settings_id():
    plan, _ = _plan_inputs()
    payload = final_plan_payload(plan)
    payload["evaluators"][0]["resolved_settings"]["population_size"] = 99

    with pytest.raises(ValueError, match="configuration ID"):
        read_final_evaluation_plan(json_bytes(payload))
