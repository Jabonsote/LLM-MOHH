"""Regression tests for final budget labels and shared execution evidence."""

from dataclasses import replace

import numpy as np
import pytest

from mohh.adapters.pymoo_crossover import PermutationCrossover
from mohh.evaluation.final_observation import FinalObservation
from mohh.evaluation.final_observation_validation import validate_final_budget_evidence
from mohh.experiments.final_checkpoints import (
    FinalCheckpointStatus,
    checkpoint_batch_from_results,
    observations_from_checkpoints,
)
from mohh.moea import default_moea_registry
from mohh.moea.checkpoints import MoeaCheckpoint
from mohh.moea.mutation import NoMutation
from mohh.operators.registry import permutation_pair
from mohh.problems.mqap import MQAP


def _observation() -> FinalObservation:
    return FinalObservation(
        candidate_id="cx",
        method="cx",
        instance_id="instance-1",
        instance_sha256="0" * 64,
        dataset_split="synthetic",
        repetition=1,
        run_id="run-1",
        seed=21,
        evaluator_moea_id="nsga2",
        operator_artifact_id="operator-sha256-1",
        representative="Best",
        generator_model_id="local-model-v1",
        generator_moea_id="moead",
        mutation_id="swap",
        crossover_probability=0.9,
        mutation_probability=0.1,
        budget_id="small",
        requested_generations=4,
        objective_evaluations=2,
        completed_generations=0,
        population_size=2,
        front=np.array([[2.0, 3.0]]),
        initial_population=np.array([[0, 1], [1, 0]], dtype=np.int32),
        initial_objectives=np.array([[2.0, 3.0], [3.0, 2.0]]),
        requested_evaluations=3,
        checkpoint_generation=1,
    )


def _later(item: FinalObservation) -> FinalObservation:
    return replace(
        item,
        budget_id="large",
        requested_evaluations=6,
        objective_evaluations=5,
        checkpoint_generation=3,
        completed_generations=2,
    )


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"requested_evaluations": 2}, "conflicting requested evaluations"),
        (
            {
                "checkpoint_generation": 3,
                "completed_generations": 2,
                "population_size": 1,
                "initial_population": None,
                "initial_objectives": None,
            },
            "conflicting checkpoint generations",
        ),
    ],
)
def test_budget_label_binds_nominal_budget_and_schedule(changes, message):
    first = _observation()
    other = replace(first, run_id="run-2", **changes)

    with pytest.raises(ValueError, match=f"budget 'small' has {message}"):
        validate_final_budget_evidence((first, other))


def test_observed_counts_can_vary_by_execution_and_schedule():
    first = _later(_observation())
    other = replace(first, run_id="run-2", objective_evaluations=9)
    different_schedule = replace(
        other,
        run_id="run-3",
        evaluator_moea_id="moead",
        checkpoint_generation=2,
        completed_generations=1,
        population_size=3,
        initial_population=None,
        initial_objectives=None,
        objective_evaluations=6,
    )
    # The actual counter can be below, equal to, or above a nominal budget.
    validate_final_budget_evidence((first, other, different_schedule))


def test_same_budget_allows_instance_specific_population_schedules():
    first = replace(
        _observation(),
        budget_id="shared-budget",
        requested_evaluations=7,
        checkpoint_generation=3,
        completed_generations=2,
        objective_evaluations=5,
    )
    second = replace(
        first,
        run_id="run-2",
        instance_id="instance-2",
        instance_sha256="1" * 64,
        population_size=3,
        initial_population=np.array([[0, 1], [1, 0], [0, 1]], dtype=np.int32),
        initial_objectives=np.array(
            [[2.0, 3.0], [3.0, 2.0], [2.0, 3.0]], dtype=np.float64
        ),
        checkpoint_generation=2,
        completed_generations=1,
        objective_evaluations=6,
    )

    validate_final_budget_evidence((first, second))


def test_same_instance_schedule_rejects_different_population_sizes():
    first = _observation()
    second = replace(
        first,
        run_id="run-2",
        population_size=3,
        objective_evaluations=3,
        initial_population=np.array([[0, 1], [1, 0], [0, 1]], dtype=np.int32),
        initial_objectives=np.array(
            [[2.0, 3.0], [3.0, 2.0], [2.0, 3.0]], dtype=np.float64
        ),
    )

    with pytest.raises(ValueError, match="conflicting population sizes"):
        validate_final_budget_evidence((first, second))


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"seed": 22}, "conflicting seeds"),
        (
            {"initial_population": np.array([[1, 0], [0, 1]], dtype=np.int32)},
            "initial cohort",
        ),
        (
            {"initial_population": np.array([[0, 1], [1, 0]], dtype=np.int64)},
            "initial cohort",
        ),
        ({"initial_objectives": np.array([[4.0, 3.0], [3.0, 2.0]])}, "initial cohort"),
        ({"initial_population": None, "initial_objectives": None}, "initial cohort"),
    ],
)
def test_shared_run_rejects_changed_evidence(changes, message):
    first = _observation()
    later = replace(_later(first), **changes)

    with pytest.raises(ValueError, match=message):
        validate_final_budget_evidence((first, later))


@pytest.mark.parametrize(
    "field, value",
    [
        ("operator_artifact_id", "operator-sha256-2"),
        ("representative", None),
        ("generator_model_id", "local-model-v2"),
        ("generator_moea_id", "nsga2"),
        ("mutation_id", "inversion"),
        ("crossover_probability", 0.8),
        ("mutation_probability", 0.2),
    ],
)
def test_shared_run_rejects_operator_or_generation_identity_changes(field, value):
    first = _observation()
    later = replace(_later(first), **{field: value})

    with pytest.raises(ValueError, match="conflicting execution settings"):
        validate_final_budget_evidence((first, later))


def test_final_observation_rejects_non_best_representative():
    with pytest.raises(ValueError, match="representative must be Best"):
        replace(_observation(), representative="Middle")


def test_shared_run_accepts_valid_evidence_in_either_order():
    first = _observation()
    later = _later(first)
    validate_final_budget_evidence((later, first))


def test_legacy_observations_without_checkpoint_metadata_remain_valid():
    first = _observation()
    legacy = replace(first, requested_evaluations=None, checkpoint_generation=None)
    another_legacy = replace(legacy, run_id="run-2")
    validate_final_budget_evidence((legacy, another_legacy, _later(first)))


@pytest.mark.parametrize("reverse", [False, True])
def test_same_budget_rejects_mixed_checkpoint_and_legacy_evidence(reverse):
    captured = _observation()
    legacy = replace(
        captured, run_id="run-2", requested_evaluations=None, checkpoint_generation=None
    )
    observations = (legacy, captured) if reverse else (captured, legacy)
    with pytest.raises(ValueError, match="conflicting requested evaluations"):
        validate_final_budget_evidence(observations)


def test_checkpoint_generation_must_agree_with_completed_generations():
    with pytest.raises(ValueError, match="checkpoint generation counters"):
        replace(_observation(), completed_generations=1)


def test_checkpoint_generation_must_follow_nominal_budget_and_population():
    with pytest.raises(ValueError, match="checkpoint generation 777.*generation 499"):
        replace(
            _observation(),
            requested_evaluations=999,
            checkpoint_generation=777,
            completed_generations=776,
            requested_generations=800,
            objective_evaluations=1500,
        )


def test_checkpoint_schedule_uses_initial_population_when_final_size_differs():
    observation = replace(
        _observation(),
        population_size=1,
        requested_evaluations=3,
        checkpoint_generation=1,
        completed_generations=0,
        objective_evaluations=2,
    )

    validate_final_budget_evidence((observation,))


def test_checkpoint_schedule_floors_budget_and_preserves_actual_count():
    observation = replace(_later(_observation()), requested_evaluations=7)

    assert observation.checkpoint_generation == 3
    assert observation.objective_evaluations == 5


def test_initial_capture_actual_counter_equals_evaluated_population_size():
    with pytest.raises(ValueError, match="initial checkpoint actual evaluations"):
        replace(_observation(), objective_evaluations=3)


def test_later_capture_actual_counter_cannot_be_smaller_than_population():
    with pytest.raises(ValueError, match="actual evaluations are below the population"):
        replace(_later(_observation()), objective_evaluations=1)


@pytest.mark.parametrize("evaluator", ["moead", "nsga2", "smsemoa"])
def test_generation_one_captures_only_the_initial_evaluation(evaluator):
    flow = np.array([[0, 1], [1, 0]])
    problem = MQAP(flow, np.array([flow, 2 * flow]))
    population = (
        {"partitions": 1, "neighbors": 2}
        if evaluator == "moead"
        else {"population_size": 4}
    )
    adapter = default_moea_registry().build_from_parameters(
        evaluator,
        {**population, "generations": 1, "evaluation_budgets": (1,)},
        PermutationCrossover(permutation_pair("cx")),
        NoMutation(),
    )
    result = adapter.run(problem, seed=21)
    template = replace(
        _observation(),
        evaluator_moea_id=evaluator,
        requested_evaluations=None,
        checkpoint_generation=None,
        requested_generations=result.requested_generations,
        objective_evaluations=result.evaluations,
        completed_generations=result.completed_generations,
        population_size=result.population_size,
        initial_population=result.initial_population,
        initial_objectives=result.initial_objectives,
    )
    (initial,) = observations_from_checkpoints(
        template, {1: "initial"}, result.checkpoints
    )

    assert initial.checkpoint_generation == 1
    assert initial.completed_generations == 0
    assert (
        initial.objective_evaluations == result.evaluations == initial.population_size
    )
    assert np.array_equal(initial.initial_population, result.initial_population)


@pytest.mark.parametrize(
    ("budget", "generation", "actual", "message"),
    [
        (6, 3, 4, "nonmonotonic"),
        (5, 2, 6, "conflicting actual evaluations"),
        (8, 2, 8, "does not match expected generation 4"),
    ],
)
def test_bridge_rejects_inconsistent_capture_evidence(
    budget, generation, actual, message
):
    template = _observation()
    first = _checkpoint(template, budget=4, generation=2, actual=5)
    second = _checkpoint(template, budget=budget, generation=generation, actual=actual)
    with pytest.raises(ValueError, match=message):
        observations_from_checkpoints(
            template, {4: "small", budget: "large"}, (first, second)
        )


def test_bridge_accepts_two_nominal_budgets_at_the_same_boundary():
    template = _observation()
    first = _checkpoint(template, budget=2, generation=1, actual=2)
    second = replace(first, requested_evaluations=3)
    observations = observations_from_checkpoints(
        template, {3: "large", 2: "small"}, (second, first)
    )

    assert [item.budget_id for item in observations] == ["small", "large"]
    assert [item.objective_evaluations for item in observations] == [2, 2]


@pytest.mark.parametrize("record_unreached", [False, True])
def test_bridge_reports_missing_or_unreached_budget(record_unreached):
    checkpoints = (
        (MoeaCheckpoint(100, None, None, None, None, None, None),)
        if record_unreached
        else ()
    )
    with pytest.raises(ValueError, match="requested checkpoint 100 was not captured"):
        observations_from_checkpoints(_observation(), {100: "unavailable"}, checkpoints)


def test_partial_checkpoint_batch_preserves_available_observation_and_statuses():
    template = _observation()
    captured = _checkpoint(template, budget=4, generation=2, actual=4)
    unreached = MoeaCheckpoint(6, None, None, None, None, None, None)

    batch = checkpoint_batch_from_results(
        template,
        {4: "budget-4", 6: "budget-6", 8: "budget-8"},
        (captured, unreached),
    )

    assert not batch.complete
    assert len(batch.observations) == 1
    assert batch.observations[0].budget_id == "budget-4"
    assert [state.status for state in batch.states] == [
        FinalCheckpointStatus.CAPTURED,
        FinalCheckpointStatus.NOT_CAPTURED,
        FinalCheckpointStatus.NOT_CAPTURED,
    ]
    assert [state.actual_evaluations for state in batch.states] == [4, None, None]
    assert [state.completed_generations for state in batch.states] == [1, None, None]


def test_partial_checkpoint_batch_is_complete_when_all_requested_budgets_exist():
    template = _observation()
    checkpoints = (
        _checkpoint(template, budget=4, generation=2, actual=4),
        _checkpoint(template, budget=6, generation=3, actual=6),
    )

    batch = checkpoint_batch_from_results(
        template, {4: "budget-4", 6: "budget-6"}, checkpoints
    )

    assert batch.complete
    assert len(batch.observations) == 2
    assert all(state.status is FinalCheckpointStatus.CAPTURED for state in batch.states)


def _checkpoint(
    item: FinalObservation, *, budget: int, generation: int, actual: int
) -> MoeaCheckpoint:
    return MoeaCheckpoint(
        requested_evaluations=budget,
        actual_evaluations=actual,
        generation=generation,
        completed_generations=generation - 1,
        population_size=item.population_size,
        front=item.front,
        solutions=np.array([[0, 1]]),
    )
