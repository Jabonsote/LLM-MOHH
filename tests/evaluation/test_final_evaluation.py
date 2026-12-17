"""Protocol tests for isolated final evaluation frames."""

import json
from base64 import b64decode
from dataclasses import replace
from hashlib import sha256

import numpy as np
import pytest
from pymoo.core.mutation import Mutation  # type: ignore[import-untyped]

from mohh.adapters.pymoo_crossover import PermutationCrossover
from mohh.adapters.pymoo_problem import PymooMQAP
from mohh.evaluation.final import (
    FRAME_METHODS,
    FinalObservation,
    evaluate_final_budget_series,
    evaluate_final_frame,
    evaluate_final_frames,
    final_frame,
)
from mohh.evaluation.final_plan import FinalEvaluationPlan
from mohh.evaluation.final_plan_contracts import FinalEvaluationCell, PlannedEvaluator
from mohh.experiments import (
    ExperimentStore,
    observations_from_checkpoints,
    publish_final_evaluation,
    publish_final_evaluation_series,
)
from mohh.experiments.final_artifact_payloads import (
    json_bytes,
    raw_observations_payload,
)
from mohh.experiments.final_evaluation import publish_partial_final_evaluation
from mohh.moea import MoeadAdapter, MoeadConfig
from mohh.moea.checkpoints import MoeaCheckpoint
from mohh.operators.permutation import permutation_pair
from mohh.problems.mqap import MQAP


def _observation(candidate, method, instance, repetition, front):
    return FinalObservation(
        candidate,
        method,
        instance,
        sha256(instance.encode()).hexdigest(),
        "synthetic",
        repetition,
        f"{candidate}-{instance}-{repetition}",
        500 + repetition,
        "moead-v1",
        "budget-small-v1",
        1,
        4,
        1,
        4,
        np.asarray(front),
    )


def _observations() -> tuple[FinalObservation, ...]:
    data = (
        ("ge-best", "ge", 0.0),
        ("llm-best", "llamea", 1.0),
        ("cx", "cx", 2.0),
        ("pmx", "pmx", 3.0),
        ("ox", "ox", 4.0),
    )
    return tuple(
        _observation(
            candidate,
            method,
            f"instance-{instance_index}",
            0,
            [[offset, 5.0 - offset], [offset + 0.5, 4.0 - offset]],
        )
        for candidate, method, offset in data
        for instance_index in range(2)
    )


def test_all_four_final_frames_have_the_expected_participants_and_artifacts():
    result = evaluate_final_frames(_observations())

    assert set(result) == {
        "ge_vs_classics",
        "llamea_vs_classics",
        "llamea_vs_ge",
        "all",
    }
    assert result["ge_vs_classics"].candidate_ids == (
        "cx",
        "ge-best",
        "ox",
        "pmx",
    )  # pbx/uobx not in fixture
    assert result["llamea_vs_classics"].candidate_ids == (
        "cx",
        "llm-best",
        "ox",
        "pmx",
    )
    assert result["llamea_vs_ge"].candidate_ids == ("ge-best", "llm-best")
    assert result["all"].candidate_ids == ("cx", "ge-best", "llm-best", "ox", "pmx")
    for frame in result.values():
        assert len(frame.observations) == len(frame.scores)
        assert set(frame.instance_bounds) == {"instance-0", "instance-1"}
        assert set(frame.consolidated_fronts) == set(frame.instance_bounds)
        assert set(frame.normalized_consolidated_fronts) == set(frame.instance_bounds)
        assert all(
            not front.flags.writeable
            for front in frame.normalized_consolidated_fronts.values()
        )
        with pytest.raises(ValueError):
            next(iter(frame.consolidated_fronts.values())).setflags(write=True)
        assert all(np.isfinite(score.hypervolume) for score in frame.scores)
        assert len(frame.median_fronts) == len(frame.candidate_ids) * 2
        assert frame.protocol_version == "final-hv-riesz-v4"


def test_partial_evaluation_persists_raw_evidence_without_publishing_frames(tmp_path):
    evaluator_settings = {"population_size": 4}
    evaluator = PlannedEvaluator("moead-v1", evaluator_settings)
    cells = tuple(
        FinalEvaluationCell(
            candidate_id=f"candidate-{method}",
            method=method,
            evaluator_moea_id=evaluator.evaluator_moea_id,
            evaluation_configuration_id=evaluator.evaluation_configuration_id,
            instance_id="instance-1",
            repetition_id=0,
            budget_id="budget-8",
        )
        for method in ("ge", "llamea", "cx", "pmx")
    )
    plan = FinalEvaluationPlan(
        cells,
        (evaluator,),
        "synthetic",
        {"instance-1": "a" * 64},
    )
    run = ExperimentStore(tmp_path).create_run({}, {}, seed=3)
    missing = (
        {
            "candidate_id": "candidate-ge",
            "budget_id": "budget-8",
            "requested_evaluations": 8,
            "status": "not_captured",
        },
    )

    artifacts = publish_partial_final_evaluation(run, (), missing, plan=plan)

    assert len(artifacts) == 3
    assert (run.directory / "raw/final-observations.json").is_file()
    assert (run.directory / "raw/final-evaluation-plan.json").is_file()
    assert (run.directory / "events/unreached-final-checkpoints.json").is_file()
    assert not tuple((run.directory / "results").glob("final-frame-*.json"))
    assert run.verify()


def test_a_single_frame_can_be_evaluated_without_unrelated_methods():
    selected = tuple(
        item for item in _observations() if item.method in {"ge", "cx", "pmx"}
    )

    result = evaluate_final_frame(selected, "ge_vs_classics")

    assert result.frame_id == "ge_vs_classics"
    assert set(result.candidate_ids) == {"ge-best", "cx", "pmx"}
    with pytest.raises(ValueError, match="missing participant"):
        evaluate_final_frame(selected, "llamea_vs_ge")


def test_a_ge_change_does_not_contaminate_llamea_classics_frame():
    baseline = evaluate_final_frames(_observations())
    changed = list(_observations())
    original = changed[0]
    changed[0] = _observation(
        original.candidate_id,
        original.method,
        original.instance_id,
        original.repetition,
        original.front + np.asarray([[0.25, 0.0], [0.25, 0.0]]),
    )
    updated = evaluate_final_frames(tuple(changed))

    assert (
        baseline["llamea_vs_classics"].instance_bounds
        == updated["llamea_vs_classics"].instance_bounds
    )
    assert baseline["ge_vs_classics"].instance_bounds != (
        updated["ge_vs_classics"].instance_bounds
    )
    assert baseline["llamea_vs_ge"].instance_bounds != (
        updated["llamea_vs_ge"].instance_bounds
    )


@pytest.mark.parametrize("method", ["ge", "llamea", "cx", "pmx", "ox", "pbx", "uobx"])
def test_observations_copy_and_freeze_raw_fronts(method):
    source = np.asarray([[1.0, 2.0], [2.0, 1.0]])
    item = _observation("candidate", method, "instance", 0, source)
    source[0, 0] = -100.0

    assert item.front[0, 0] == 1.0
    assert not item.front.flags.writeable
    with pytest.raises(ValueError):
        item.front.setflags(write=True)


def test_test_observations_require_and_freeze_initial_evaluation_cohort():
    values = dict(
        candidate_id="candidate",
        method="cx",
        instance_id="instance",
        instance_sha256=sha256(b"instance").hexdigest(),
        dataset_split="test",
        repetition=0,
        run_id="run",
        seed=500,
        evaluator_moea_id="moead",
        budget_id="small",
        requested_generations=1,
        objective_evaluations=4,
        completed_generations=1,
        population_size=4,
        front=np.asarray([[1.0, 2.0]]),
        evaluation_configuration_id="cx-null-mutation-v1",
        initial_population_group_id="instance-repetition-0",
        sampling_configuration_id="PermutationRandomSampling",
        sampling_seed=500,
        operator_artifact_id="cx-artifact-v1",
        mutation_id="none",
        crossover_probability=1.0,
        mutation_probability=0.0,
    )
    with pytest.raises(ValueError, match="initial population"):
        FinalObservation(**values)
    initial = np.asarray([[0, 1], [1, 0], [0, 0], [1, 1]])
    objectives = np.asarray([[2.0, 1.0], [1.0, 2.0], [0.5, 0.5], [0.8, 0.8]])
    item = FinalObservation(
        **values,
        initial_population=initial,
        initial_objectives=objectives,
        moea_elapsed_ns=100,
    )
    initial[0, 0] = 99
    assert item.initial_population[0, 0] == 0
    assert item.initial_population.dtype == np.dtype(np.int64)
    assert not item.initial_population.flags.writeable
    assert not item.initial_objectives.flags.writeable
    with pytest.raises(ValueError):
        item.initial_population.setflags(write=True)


def test_initial_population_preserves_real_decision_dtype():
    source = np.asarray([[0, 1], [2, 0], [1, 1], [0, 0]], dtype=np.int64)
    observation = replace(
        _observations()[0],
        initial_population=source,
        initial_objectives=np.asarray([[1.0, 2.0], [2.0, 1.0], [0.5, 0.5], [0.8, 0.8]]),
    )

    assert observation.initial_population.dtype == source.dtype
    assert not observation.initial_population.flags.writeable


def test_initial_population_rejects_nonnumeric_decisions():
    with pytest.raises(ValueError, match="finite numeric matrix"):
        replace(
            _observations()[0],
            initial_population=np.asarray([["x"]]),
            initial_objectives=np.asarray([[1.0, 2.0]]),
        )


def test_degenerate_instance_is_recorded_without_aborting_frame():
    observations = tuple(
        _observation(name, method, "instance", 0, [[value, 1.0]])
        for name, method, value in (
            ("ge", "ge", 1.0),
            ("llm", "llamea", 2.0),
            ("cx", "cx", 3.0),
            ("pmx", "pmx", 4.0),
        )
    )

    result = evaluate_final_frames(observations)["all"]

    assert result.instance_diagnostics == {
        "instance": "invalid_zero_width_scale: objective_indices=[0, 1]"
    }
    assert result.observations == observations
    assert result.scores == ()
    assert result.median_fronts == ()


def test_frames_reject_training_data_mixed_context_and_unpaired_runs():
    baseline = _observations()
    with pytest.raises(ValueError, match="test or synthetic"):
        replace(baseline[0], dataset_split="train")
    with pytest.raises(ValueError, match="mix datasets or budgets"):
        evaluate_final_frames(
            (baseline[0], replace(baseline[1], budget_id="budget-other"), *baseline[2:])
        )
    with pytest.raises(ValueError, match="same seed"):
        evaluate_final_frames(
            (baseline[0], replace(baseline[1], seed=999), *baseline[2:])
        )
    incomplete = tuple(
        item
        for item in baseline
        if not (item.candidate_id == "pmx" and item.instance_id == "instance-0")
    )
    with pytest.raises(ValueError, match="incomplete or unpaired"):
        evaluate_final_frames(incomplete)


def _multi_evaluator_observations():
    values = []
    initial = np.asarray([[0, 1], [1, 0], [0, 0], [1, 1]], dtype=np.int64)
    objectives = np.asarray([[0.0, 1.0], [1.0, 0.0], [0.5, 0.5], [0.8, 0.8]])
    for item in _observations():
        for evaluator in ("moead", "nsga2"):
            values.append(
                replace(
                    item,
                    run_id=f"{item.run_id}-{evaluator}",
                    evaluator_moea_id=evaluator,
                    evaluation_configuration_id=f"{evaluator}-null-mutation",
                    generator_moea_id=(
                        "moead" if item.method in {"ge", "llamea"} else None
                    ),
                    generator_model_id=(
                        "small-local-model" if item.method == "llamea" else None
                    ),
                    operator_artifact_id=f"operator-{item.candidate_id}",
                    representative="Best" if item.method == "ge" else None,
                    initial_population_group_id=(
                        f"{item.instance_id}-repetition-{item.repetition}"
                    ),
                    sampling_configuration_id="fixed-bank-v1",
                    sampling_seed=item.seed,
                    paired_initial_population=True,
                    initial_population=initial,
                    initial_objectives=objectives,
                    front=(
                        np.vstack((item.front, [[-1.0, 5.0], [5.0, -1.0]]))
                        if evaluator == "nsga2"
                        else item.front
                    ),
                    mutation_id="none",
                    crossover_probability=1.0,
                    mutation_probability=0.0,
                )
            )
    return tuple(values)


def test_frame_aggregates_evaluator_moeas_but_medians_keep_configurations_separate():
    observations = _multi_evaluator_observations()
    result = evaluate_final_frames(observations)["all"]

    assert result.evaluator_moea_ids == ("moead", "nsga2")
    assert len(result.scores) == len(observations)
    assert len(result.median_fronts) == len(result.scores)
    assert {score.evaluator_moea_id for score in result.scores} == {
        "moead",
        "nsga2",
    }
    base = evaluate_final_frames(
        tuple(item for item in observations if item.evaluator_moea_id == "moead")
    )["all"]
    assert result.instance_bounds != base.instance_bounds


def test_paired_initial_population_mismatch_is_rejected_even_with_same_seed():
    observations = list(_multi_evaluator_observations())
    index = next(
        index
        for index, item in enumerate(observations)
        if item.evaluator_moea_id == "nsga2"
    )
    observations[index] = replace(
        observations[index],
        initial_population=observations[index].initial_population + 1,
    )

    assert observations[index].seed == observations[0].seed
    assert observations[index].repetition == observations[0].repetition
    assert (
        observations[index].initial_population_sha256
        != observations[0].initial_population_sha256
    )

    with pytest.raises(ValueError, match="different initial populations"):
        evaluate_final_frames(tuple(observations))


def test_initial_population_hash_is_stable_and_includes_dtype_and_shape():
    observation = _multi_evaluator_observations()[0]
    same_content = replace(
        observation, initial_population=observation.initial_population.copy()
    )
    different_dtype = replace(
        observation,
        initial_population=observation.initial_population.astype(np.float64),
    )
    different_shape = replace(
        observation,
        population_size=2,
        initial_population=observation.initial_population[:2].copy(),
        initial_objectives=observation.initial_objectives[:2].copy(),
    )

    assert (
        observation.initial_population_sha256 == same_content.initial_population_sha256
    )
    assert (
        observation.initial_population_sha256
        != different_dtype.initial_population_sha256
    )
    assert (
        observation.initial_population_sha256
        != different_shape.initial_population_sha256
    )


def test_paired_design_rejects_different_sampler_identity_across_evaluators():
    observations = tuple(
        replace(item, sampling_configuration_id="other-sampler-v1")
        if item.evaluator_moea_id == "nsga2"
        else item
        for item in _multi_evaluator_observations()
    )

    with pytest.raises(ValueError, match="incomplete or unpaired"):
        evaluate_final_frames(observations)


def test_paired_comparisons_allow_distinct_population_sizes_by_evaluator():
    observations = _multi_evaluator_observations()
    reduced_population = np.asarray([[0, 1], [1, 0], [0, 0]], dtype=np.int64)
    reduced_objectives = np.asarray([[0.0, 1.0], [1.0, 0.0], [0.5, 0.5]])
    observations = tuple(
        replace(
            item,
            population_size=3,
            initial_population_group_id=(
                f"{item.instance_id}-repetition-{item.repetition}-size-3"
            ),
            initial_population=(
                reduced_population
                if item.evaluator_moea_id == "nsga2"
                else item.initial_population
            ),
            initial_objectives=(
                reduced_objectives
                if item.evaluator_moea_id == "nsga2"
                else item.initial_objectives
            ),
        )
        if item.evaluator_moea_id == "nsga2"
        else item
        for item in observations
    )

    results = evaluate_final_frames(observations)

    assert set(results["all"].evaluator_moea_ids) == {"moead", "nsga2"}


def test_explicitly_unpaired_sampling_streams_allow_distinct_initial_populations():
    observations = tuple(
        replace(
            item,
            paired_initial_population=False,
            sampling_seed=item.seed + 100,
            initial_population_group_id=f"unpaired-{item.instance_id}-{item.repetition}",
            initial_population=item.initial_population[::-1],
        )
        if item.evaluator_moea_id == "nsga2"
        else replace(item, paired_initial_population=False)
        for item in _multi_evaluator_observations()
    )

    result = evaluate_final_frames(observations)["all"]

    assert len(result.scores) == len(observations)


def test_test_observation_cannot_bypass_population_pairing_with_another_group_id():
    observations = list(_multi_evaluator_observations())
    observations = [replace(item, dataset_split="test") for item in observations]
    index = next(
        index
        for index, item in enumerate(observations)
        if item.evaluator_moea_id == "nsga2"
    )
    item = observations[index]
    observations[index] = replace(
        item,
        initial_population_group_id="unrelated-group",
        initial_population=item.initial_population[::-1],
    )

    with pytest.raises(ValueError, match="incomplete or unpaired"):
        evaluate_final_frames(tuple(observations))


def test_test_observation_requires_initial_population_provenance():
    observations = [
        replace(item, dataset_split="test") for item in _multi_evaluator_observations()
    ]
    observations[0] = replace(
        observations[0],
        dataset_split="test",
        initial_population_group_id=None,
    )

    with pytest.raises(ValueError, match="lacks test initial-population provenance"):
        evaluate_final_frames(tuple(observations))


def test_test_observations_require_complete_method_and_operator_identity():
    with pytest.raises(ValueError, match="complete operator provenance"):
        replace(
            _multi_evaluator_observations()[0],
            dataset_split="test",
            evaluation_configuration_id="resolved-config",
            operator_artifact_id=None,
        )


def test_configuration_identity_cannot_alias_different_operator_settings():
    observations = list(_multi_evaluator_observations())
    index = next(
        index
        for index, item in enumerate(observations)
        if item.evaluator_moea_id == "nsga2"
    )
    observations[index] = replace(observations[index], mutation_probability=0.5)

    with pytest.raises(ValueError, match="identity refers to different settings"):
        evaluate_final_frames(tuple(observations))


def test_median_front_is_an_observed_run_selected_by_sorted_hypervolume():
    observations = tuple(
        replace(
            item,
            repetition=repetition,
            run_id=f"{item.run_id}-{repetition}",
            seed=item.seed + repetition * 100,
            front=item.front + np.asarray([[repetition * 0.1, -repetition * 0.1]] * 2),
        )
        for item in _observations()
        for repetition in range(3)
    )

    frame = evaluate_final_frames(observations)["all"]

    for median in frame.median_fronts:
        scores = sorted(
            (
                item
                for item in frame.scores
                if item.candidate_id == median.candidate_id
                and item.instance_id == median.instance_id
            ),
            key=lambda item: item.hypervolume,
        )
        assert median.hypervolume == scores[1].hypervolume
        assert median.repetition == scores[1].repetition
        assert not median.raw_front.flags.writeable
        assert not median.normalized_front.flags.writeable
        with pytest.raises(ValueError):
            median.raw_front.setflags(write=True)


def test_frame_snapshot_identity_tracks_context_and_raw_fronts():
    first = evaluate_final_frames(_observations())
    changed = list(_observations())
    old = changed[0]
    changed[0] = _observation(
        old.candidate_id,
        old.method,
        old.instance_id,
        old.repetition,
        old.front + np.asarray([[0.0, 0.1], [0.0, 0.1]]),
    )
    second = evaluate_final_frames(tuple(changed))

    assert first["all"].snapshot_id != second["all"].snapshot_id
    assert first["llamea_vs_classics"].snapshot_id == (
        second["llamea_vs_classics"].snapshot_id
    )


def test_frame_snapshot_identity_tracks_sampling_configuration_and_seed():
    baseline = _observations()
    changed = tuple(
        replace(
            item,
            sampling_configuration_id="shared-permutation-population-v1",
            sampling_seed=777,
        )
        for item in baseline
    )

    assert (
        evaluate_final_frames(baseline)["all"].snapshot_id
        != evaluate_final_frames(changed)["all"].snapshot_id
    )


def test_frame_snapshot_identity_tracks_initial_cohort():
    baseline = _observations()
    item = baseline[0]
    initial = np.asarray([[0, 1], [1, 0], [0, 0], [1, 1]])
    objectives = np.asarray([[1.0, 2.0], [2.0, 1.0], [0.5, 0.5], [0.8, 0.8]])
    captured = replace(item, initial_population=initial, initial_objectives=objectives)
    altered = replace(
        captured,
        initial_population=np.asarray([[1, 0], [0, 1], [0, 0], [1, 1]]),
    )
    first = evaluate_final_frames((captured, *baseline[1:]))
    second = evaluate_final_frames((altered, *baseline[1:]))
    assert first["all"].snapshot_id != second["all"].snapshot_id


def test_frame_snapshot_identity_excludes_nonscientific_timing_values():
    baseline = _observations()
    changed = replace(
        baseline[0],
        moea_elapsed_ns=999,
        adapter_setup_ns=123,
        pymoo_run_ns=876,
    )
    first = evaluate_final_frames(baseline)
    second = evaluate_final_frames((changed, *baseline[1:]))

    assert first["all"].snapshot_id == second["all"].snapshot_id


def test_frame_snapshot_identity_is_independent_of_observation_order():
    observations = _observations()

    forward = evaluate_final_frames(observations)["all"]
    reversed_order = evaluate_final_frames(tuple(reversed(observations)))["all"]

    assert forward.snapshot_id == reversed_order.snapshot_id


def test_frame_definitions_are_read_only_and_method_sets_are_explicit():
    assert FRAME_METHODS["ge_vs_classics"] == {"ge", "cx", "pmx", "ox", "pbx", "uobx"}
    with pytest.raises(TypeError):
        FRAME_METHODS["new"] = frozenset({"ge"})


def test_final_frame_specs_declare_final_variation_defaults():
    assert final_frame("ge_vs_classics").mutation_id == "none"
    assert final_frame("ge_vs_classics").mutation_probability == 0.0
    assert final_frame("ge_vs_classics").crossover_probability == 1.0
    assert final_frame("llamea_vs_ge").methods == ("llamea", "ge")
    assert final_frame("all").methods == (
        "ge",
        "llamea",
        "cx",
        "pmx",
        "ox",
        "pbx",
        "uobx",
    )
    assert final_frame("all").mutation_id == "none"
    assert final_frame("all").crossover_probability == 1.0
    with pytest.raises(ValueError, match="unknown final comparison frame"):
        final_frame("unknown")


def test_raw_payload_reuses_exact_arrays_across_candidates_and_budgets():
    base, _, other = _observations()[:3]
    population = np.array([[0, 1], [1, 0], [0, 0], [1, 1]], dtype=">i4")
    objectives = np.array([[-0.0, 2.0], [2.0, 1.0], [0.5, 0.5], [0.8, 0.8]])
    first = replace(base, initial_population=population, initial_objectives=objectives)
    second = replace(first, budget_id="later-budget")
    third = replace(
        other, initial_population=population.copy(), initial_objectives=objectives + 1
    )

    raw = json.loads(json_bytes(raw_observations_payload((first, second, third, base))))

    assert raw["schema"] == "final-observations-8"
    rows, arrays = raw["observations"], raw["initial_arrays"]
    assert len(arrays) == 3
    for field, matrix in (("population", population), ("objectives", objectives)):
        ref = f"initial_{field}_sha256"
        key = rows[0][ref]
        record = arrays[key]
        metadata = json.dumps(
            [matrix.dtype.str, list(matrix.shape)], separators=(",", ":")
        ).encode("ascii")
        assert key == sha256(metadata + b"\0" + matrix.tobytes()).hexdigest()
        assert rows[1][ref] == key
        assert rows[3][ref] is None
        assert all(f"initial_{field}" not in row for row in rows)
        assert record["dtype"] == matrix.dtype.str
        assert record["shape"] == list(matrix.shape)
        assert b64decode(record["base64"], validate=True) == matrix.tobytes()
    assert rows[2]["initial_population_sha256"] == rows[0]["initial_population_sha256"]
    assert rows[2]["initial_objectives_sha256"] != rows[0]["initial_objectives_sha256"]


@pytest.mark.parametrize("change", ["dtype", "shape", "bytes"])
def test_raw_payload_keeps_distinct_array_identities(change):
    base = _observations()[0]
    population = np.arange(8, dtype=np.int32).reshape(4, 2)
    alternative = {
        "dtype": population.view(np.uint32),
        "shape": population.reshape(2, 4),
        "bytes": population + 1,
    }[change]
    observations = tuple(
        replace(
            base,
            population_size=len(values),
            initial_population=values,
            initial_objectives=np.zeros((len(values), 2)),
        )
        for values in (population, alternative)
    )

    raw = raw_observations_payload(observations)

    keys = {row["initial_population_sha256"] for row in raw["observations"]}
    assert len(keys) == 2
    assert keys <= raw["initial_arrays"].keys()


def test_final_frames_persist_raw_data_and_separate_hash_checked_snapshots(tmp_path):
    observations = list(_observations())
    observations[0] = replace(
        observations[0],
        initial_population=np.asarray([[0, 1], [1, 0], [0, 0], [1, 1]]),
        initial_objectives=np.asarray([[1.0, 2.0], [2.0, 1.0], [0.5, 0.5], [0.8, 0.8]]),
        moea_elapsed_ns=100,
        adapter_setup_ns=20,
        pymoo_run_ns=70,
    )
    observations = tuple(observations)
    frames = evaluate_final_frames(observations)
    run = ExperimentStore(tmp_path).create_run(
        {"protocol": "final-smoke"}, {"dataset": "synthetic"}, seed=500
    )

    artifacts = publish_final_evaluation(run, observations, frames)

    assert {item["path"] for item in artifacts} == {
        f"results/final-frame-{name}.json" for name in FRAME_METHODS
    }
    raw = json.loads((run.directory / "raw/final-observations.json").read_text())
    assert len(raw["observations"]) == len(observations)
    assert raw["schema"] == "final-observations-8"
    row = raw["observations"][0]
    snapshot = raw["initial_arrays"][row["initial_population_sha256"]]
    population = np.frombuffer(
        b64decode(snapshot["base64"], validate=True), dtype=snapshot["dtype"]
    ).reshape(snapshot["shape"])
    np.testing.assert_array_equal(population, observations[0].initial_population)
    assert raw["observations"][0]["adapter_setup_ns"] == 20
    assert raw["observations"][0]["pymoo_run_ns"] == 70
    for artifact in artifacts:
        content = (run.directory / artifact["path"]).read_bytes()
        assert sha256(content).hexdigest() == artifact["sha256"]
        snapshot = json.loads(content)
        assert (
            snapshot["raw_observations_sha256"]
            == sha256(
                (run.directory / "raw/final-observations.json").read_bytes()
            ).hexdigest()
        )
        assert snapshot["dataset_split"] == "synthetic"
        assert len(snapshot["median_fronts"]) == len(snapshot["candidate_ids"]) * 2
        assert set(snapshot["normalized_consolidated_fronts"]) == {
            "instance-0",
            "instance-1",
        }


def test_persistence_rejects_frames_derived_from_different_observations(tmp_path):
    observations = _observations()
    frames = evaluate_final_frames(observations)
    changed = list(observations)
    changed[0] = replace(changed[0], front=changed[0].front + 0.1)
    run = ExperimentStore(tmp_path).create_run(
        {"protocol": "final-smoke"}, {"dataset": "synthetic"}, seed=500
    )

    with pytest.raises(ValueError, match="does not match"):
        publish_final_evaluation(run, tuple(changed), frames)

    assert not (run.directory / "raw/final-observations.json").exists()


def test_moea_checkpoints_expand_and_persist_both_budget_counters(tmp_path):
    template = _observations()[0]
    checkpoints = (
        MoeaCheckpoint(
            8,
            8,
            2,
            1,
            4,
            template.front,
            np.asarray([[0, 1], [1, 0]]),
        ),
        MoeaCheckpoint(500, None, None, None, None, None, None),
    )

    observations = observations_from_checkpoints(
        template,
        {8: "budget-8"},
        checkpoints,
    )

    assert len(observations) == 1
    assert observations[0].run_id == template.run_id
    assert observations[0].budget_id == "budget-8"
    assert observations[0].objective_evaluations == 8
    assert observations[0].completed_generations == 1
    assert observations[0].requested_evaluations == 8
    assert observations[0].checkpoint_generation == 2
    with pytest.raises(ValueError, match="was not captured"):
        observations_from_checkpoints(template, {500: "budget-500"}, checkpoints)

    persisted_observations = tuple(
        replace(
            item,
            requested_evaluations=8,
            checkpoint_generation=2,
            objective_evaluations=8,
        )
        if item.candidate_id == template.candidate_id
        and item.instance_id == template.instance_id
        else item
        for item in _observations()
    )
    run = ExperimentStore(tmp_path).create_run(
        {"protocol": "checkpoint-budget"}, {"dataset": "synthetic"}, seed=500
    )
    publish_final_evaluation(
        run,
        persisted_observations,
        evaluate_final_frames(persisted_observations),
    )
    raw = json.loads((run.directory / "raw/final-observations.json").read_text())
    saved = next(
        item
        for item in raw["observations"]
        if item["candidate_id"] == template.candidate_id
        and item["instance_id"] == template.instance_id
    )
    assert saved["requested_evaluations"] == 8
    assert saved["objective_evaluations"] == 8
    assert saved["checkpoint_generation"] == 2


def test_one_runner_execution_captures_paired_budget_observations(monkeypatch):
    class NoMutation(Mutation):  # type: ignore[misc]
        def _do(self, problem, values, **kwargs):  # type: ignore[no-untyped-def]
            return values

    import mohh.moea.moead as moead_module

    original_minimize = moead_module.minimize
    runner_calls = 0

    def count_runner_calls(*args, **kwargs):
        nonlocal runner_calls
        runner_calls += 1
        return original_minimize(*args, **kwargs)

    monkeypatch.setattr(moead_module, "minimize", count_runner_calls)
    problem = MQAP(
        np.asarray([[0, 1], [1, 0]]),
        np.asarray([[[0, 1], [1, 0]], [[0, 2], [2, 0]]]),
    )
    result = MoeadAdapter(
        PermutationCrossover(permutation_pair("cx")), NoMutation()
    ).run(
        PymooMQAP(problem),
        MoeadConfig(
            partitions=1,
            neighbors=2,
            generations=2,
            evaluation_budgets=(2, 4, 100),
        ),
        seed=42,
    )
    template = replace(
        _observations()[0],
        initial_population=result.initial_population,
        initial_objectives=result.initial_objectives,
        population_size=result.population_size,
    )

    observations = observations_from_checkpoints(
        template,
        {2: "budget-2", 4: "budget-4"},
        result.checkpoints,
    )

    assert runner_calls == 1
    assert len(observations) == 2
    assert {item.run_id for item in observations} == {template.run_id}
    assert {item.budget_id for item in observations} == {"budget-2", "budget-4"}
    assert np.array_equal(
        observations[0].initial_population, observations[1].initial_population
    )
    assert np.array_equal(
        observations[0].initial_objectives, observations[1].initial_objectives
    )
    unavailable = next(
        item for item in result.checkpoints if item.requested_evaluations == 100
    )
    assert not unavailable.captured
    assert unavailable.front is None
    assert unavailable.solutions is None
    with pytest.raises(ValueError, match="was not captured"):
        observations_from_checkpoints(template, {100: "budget-100"}, result.checkpoints)


def test_final_evaluation_series_keeps_budget_scales_independent(tmp_path, monkeypatch):
    small = _observations()
    large = tuple(
        replace(
            item,
            budget_id="budget-large",
            objective_evaluations=8,
            front=item.front + np.asarray([[0.25, 0.0], [0.25, 0.0]]),
        )
        for item in small
    )
    observations = small + large

    frames = evaluate_final_budget_series(observations)
    run = ExperimentStore(tmp_path).create_run(
        {"protocol": "final-series"}, {"dataset": "synthetic"}, seed=500
    )
    original_write = type(run).write_artifact
    calls = 0

    def fail_after_first_frame(self, category, name, content):
        nonlocal calls
        calls += 1
        if calls == 3:
            raise OSError("simulated interruption")
        return original_write(self, category, name, content)

    monkeypatch.setattr(type(run), "write_artifact", fail_after_first_frame)
    with pytest.raises(OSError, match="simulated interruption"):
        publish_final_evaluation_series(run, observations, frames)

    monkeypatch.setattr(type(run), "write_artifact", original_write)
    artifacts = publish_final_evaluation_series(run, observations, frames)

    assert len(frames) == len(FRAME_METHODS) * 2
    assert len(artifacts) == len(frames)
    assert len({item["path"] for item in artifacts}) == len(frames)
    assert len(
        json.loads((run.directory / "raw/final-observations.json").read_text())[
            "observations"
        ]
    ) == len(observations)
    assert len(run.verify_artifacts()) >= len(artifacts) + 1
