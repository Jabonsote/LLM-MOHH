"""Tests for the common execution contract around MOEA/D."""

import numpy as np
import pytest

from mohh.adapters.pymoo_crossover import PermutationCrossover
from mohh.moea import (
    MoeadContractAdapter,
    MoeadRunConfig,
    ParallelMoeadRunConfig,
)
from mohh.moea.contracts import MoeaResult
from mohh.moea.moead_contract import (
    moead_adapter,
    parallel_moead_adapter,
)
from mohh.moea.mutation import NoMutation
from mohh.moea.pymoo_adapter import PymooRunConfig
from mohh.operators.registry import permutation_pair
from mohh.problems.mqap import MQAP


def test_moead_contract_adapter_returns_common_result():
    problem = MQAP(
        np.array([[0, 1], [1, 0]]),
        np.array([[[0, 1], [1, 0]], [[0, 2], [2, 0]]]),
    )
    adapter = MoeadContractAdapter(
        MoeadRunConfig(partitions=1, neighbors=2, generations=1),
        PermutationCrossover(permutation_pair("cx")),
        NoMutation(),
    )
    result = adapter.run(problem, seed=5)
    assert result.status == "completed"
    assert result.completed_generations == 1


def test_moead_contract_passes_evaluation_budgets_to_adapter():
    problem = MQAP(
        np.array([[0, 1], [1, 0]]),
        np.array([[[0, 1], [1, 0]], [[0, 2], [2, 0]]]),
    )
    adapter = MoeadContractAdapter(
        MoeadRunConfig(
            partitions=1,
            neighbors=2,
            generations=2,
            evaluation_budgets=(2, 4, 100),
        ),
        PermutationCrossover(permutation_pair("cx")),
        NoMutation(),
    )

    result = adapter.run(problem, seed=5)

    assert [item.requested_evaluations for item in result.checkpoints] == [2, 4, 100]
    assert [item.captured for item in result.checkpoints] == [True, True, False]


@pytest.mark.parametrize(("objectives", "population_size"), ((2, 4), (3, 10)))
def test_moead_contract_population_is_derived_for_objective_count(
    objectives, population_size
):
    problem = MQAP(
        np.array([[0, 1], [1, 0]]),
        np.stack([np.array([[0, i + 1], [i + 1, 0]]) for i in range(objectives)]),
    )
    adapter = MoeadContractAdapter(
        MoeadRunConfig(partitions=3, neighbors=2, generations=1),
        PermutationCrossover(permutation_pair("cx")),
        NoMutation(),
    )

    result = adapter.run(problem, seed=5)

    assert result.population_size == population_size
    assert result.front.shape[1] == objectives


def test_moead_run_config_rejects_conflicting_cardinality():
    with pytest.raises(ValueError, match="either partitions or population_size"):
        MoeadRunConfig(population_size=99, partitions=3)


def test_moead_validates_neighbor_count_for_problem_objective_dimension():
    problem = MQAP(
        np.array([[0, 1], [1, 0]]),
        np.array([[[0, 1], [1, 0]], [[0, 2], [2, 0]]]),
    )
    config = MoeadRunConfig(partitions=3, neighbors=5)

    with pytest.raises(ValueError, match=r"reference directions \(4\)"):
        config.validate_problem(problem)


def test_moead_run_config_defaults_to_canonical_profile():
    config = MoeadRunConfig()

    assert config.direction_method == "energy"
    assert config.population_size == 105
    assert config.generations == 500


def test_moead_json_budget_lists_are_normalized_to_immutable_tuples():
    config = MoeadRunConfig(evaluation_budgets=[10, 20])

    assert config.evaluation_budgets == (10, 20)


def test_parallel_moead_accepts_an_explicit_process_count():
    config = ParallelMoeadRunConfig(parallel_processes=2)

    assert config.parallel_processes == 2


def test_parallel_moead_rejects_a_non_parallel_config():
    with pytest.raises(TypeError, match="requires ParallelMoeadRunConfig"):
        parallel_moead_adapter(
            MoeadRunConfig(),
            PermutationCrossover(permutation_pair("cx")),
            NoMutation(),
        )


def test_parallel_moead_preserves_the_initial_cohort_and_batch_budget():
    problem = MQAP(
        np.array([[0, 1], [1, 0]]),
        np.array([[[0, 1], [1, 0]], [[0, 2], [2, 0]]]),
    )
    config = ParallelMoeadRunConfig(
        population_size=4,
        partitions=None,
        direction_method="energy",
        neighbors=2,
        generations=2,
        parallel_processes=2,
    )
    crossover = PermutationCrossover(permutation_pair("cx"))
    parallel = parallel_moead_adapter(config, crossover, NoMutation())
    serial = MoeadContractAdapter(
        config, PermutationCrossover(permutation_pair("cx")), NoMutation()
    )

    parallel_result = parallel.run(problem, seed=5)
    serial_result = serial.run(problem, seed=5)

    assert parallel_result.evaluations == 8
    assert parallel_result.population_size == 4
    assert np.array_equal(
        parallel_result.initial_population, serial_result.initial_population
    )


@pytest.mark.parametrize("size, objectives", [(2, 2), (99, 3), (100, 5)])
def test_mqap_batch_preserves_integer_objectives_and_validation(size, objectives):
    rng = np.random.default_rng(42)
    problem = MQAP(
        rng.integers(100, size=(size, size)),
        rng.integers(100, size=(objectives, size, size)),
    )
    x = np.array([rng.permutation(size) for _ in range(105)])
    np.testing.assert_array_equal(
        problem.evaluate_batch(x), [problem.evaluate(row) for row in x]
    )
    for invalid in (x.astype(float), x[:, :-1], np.zeros_like(x)):
        with pytest.raises(ValueError, match="permutations"):
            problem.evaluate_batch(invalid)


def test_vectorized_parallel_moead_matches_process_pool():
    from dataclasses import replace

    rng = np.random.default_rng(42)
    problem = MQAP(
        rng.integers(100, size=(12, 12)), rng.integers(100, size=(3, 12, 12))
    )
    config = ParallelMoeadRunConfig(
        population_size=12,
        partitions=None,
        direction_method="energy",
        neighbors=3,
        generations=5,
    )
    assert config.parallel_processes == 1
    results = [
        parallel_moead_adapter(
            replace(config, parallel_processes=count),
            PermutationCrossover(permutation_pair("ox")),
            NoMutation(),
        ).run(problem, 42)
        for count in (1, 2)
    ]
    for field in ("initial_objectives", "solutions", "front", "evaluations"):
        np.testing.assert_array_equal(
            getattr(results[0], field), getattr(results[1], field)
        )


def test_moead_rejects_duplicate_policy_it_does_not_implement():
    with pytest.raises(ValueError, match="does not expose eliminate_duplicates"):
        MoeadRunConfig(eliminate_duplicates=True)


def test_moead_contract_injects_the_sampling_strategy():
    from pymoo.core.sampling import Sampling  # type: ignore[import-untyped]

    class RejectSampling(Sampling):
        def _do(self, problem, n_samples, **kwargs):
            raise RuntimeError("injected sampler invoked")

    adapter = MoeadContractAdapter(
        MoeadRunConfig(partitions=1, neighbors=2, generations=1),
        PermutationCrossover(permutation_pair("cx")),
        NoMutation(),
        RejectSampling(),
    )
    problem = MQAP(
        np.array([[0, 1], [1, 0]]),
        np.array([[[0, 1], [1, 0]], [[0, 2], [2, 0]]]),
    )

    with pytest.raises(RuntimeError, match="injected sampler invoked"):
        adapter.run(problem, seed=5)


def test_moead_registry_factory_rejects_generic_run_config():
    with pytest.raises(TypeError, match="MoeadRunConfig"):
        moead_adapter(
            PymooRunConfig(generations=1),
            PermutationCrossover(permutation_pair("cx")),
            NoMutation(),
        )


def test_parallel_moead_registry_factory_rejects_generic_run_config():
    with pytest.raises(
        TypeError, match="parallel MOEA/D requires ParallelMoeadRunConfig"
    ):
        parallel_moead_adapter(
            PymooRunConfig(generations=1),
            PermutationCrossover(permutation_pair("cx")),
            NoMutation(),
        )


def test_common_moea_result_rejects_inconsistent_scientific_shapes():
    values = dict(
        front=np.ones((2, 2)),
        solutions=np.ones((1, 2)),
        evaluations=1,
        generations=1,
        requested_generations=1,
        completed_generations=1,
        population_size=2,
        seed=1,
        status="completed",
    )
    with pytest.raises(ValueError, match="matching rows"):
        MoeaResult(**values)
    values["solutions"] = np.ones((2, 2))
    values["front"] = np.array([[np.nan, 1.0], [1.0, 2.0]])
    with pytest.raises(ValueError, match="finite"):
        MoeaResult(**values)


def test_common_moea_result_copies_and_freezes_initial_population():
    initial = np.asarray([[0, 1], [1, 0]])
    objectives = np.asarray([[1.0, 2.0], [2.0, 1.0]])
    result = MoeaResult(
        front=np.asarray([[1.0, 2.0]]),
        solutions=np.asarray([[0, 1]]),
        evaluations=2,
        generations=1,
        requested_generations=1,
        completed_generations=1,
        population_size=2,
        seed=1,
        status="completed",
        initial_population=initial,
        initial_objectives=objectives,
    )
    initial[0, 0] = 99
    assert result.initial_population.tolist() == [[0, 1], [1, 0]]
    assert not result.initial_population.flags.writeable
    assert not result.initial_objectives.flags.writeable


def test_common_moea_result_rejects_mismatched_initial_objectives():
    with pytest.raises(ValueError, match="initial objectives"):
        MoeaResult(
            front=np.ones((1, 2)),
            solutions=np.ones((1, 2)),
            evaluations=2,
            generations=1,
            requested_generations=1,
            completed_generations=1,
            population_size=2,
            seed=1,
            status="completed",
            initial_population=np.ones((2, 2)),
            initial_objectives=np.ones((1, 2)),
        )


def test_common_moea_result_rejects_initial_population_with_wrong_width():
    with pytest.raises(ValueError, match="initial objectives"):
        MoeaResult(
            front=np.ones((1, 2)),
            solutions=np.ones((1, 3)),
            evaluations=2,
            generations=1,
            requested_generations=1,
            completed_generations=1,
            population_size=2,
            seed=1,
            status="completed",
            initial_population=np.ones((2, 2)),
            initial_objectives=np.ones((2, 2)),
        )


def test_common_moea_result_rejects_half_captured_initial_cohort():
    with pytest.raises(ValueError, match="provided together"):
        MoeaResult(
            front=np.ones((1, 2)),
            solutions=np.ones((1, 2)),
            evaluations=2,
            generations=1,
            requested_generations=1,
            completed_generations=1,
            population_size=2,
            seed=1,
            status="completed",
            initial_population=np.ones((2, 2)),
        )


def test_common_moea_result_requires_solution_matrix():
    with pytest.raises(ValueError, match="solutions must be a matrix"):
        MoeaResult(
            front=np.ones((1, 2)),
            solutions=np.ones(2),
            evaluations=2,
            generations=1,
            requested_generations=1,
            completed_generations=1,
            population_size=2,
            seed=1,
            status="completed",
        )


def test_common_moea_result_rejects_invalid_phase_timing():
    with pytest.raises(ValueError, match="phase timings"):
        MoeaResult(
            front=np.ones((1, 2)),
            solutions=np.ones((1, 2)),
            evaluations=2,
            generations=1,
            requested_generations=1,
            completed_generations=1,
            population_size=2,
            seed=1,
            status="completed",
            adapter_setup_ns=True,
        )


def test_common_moea_result_rejects_boolean_counters_and_seed():
    values = dict(
        front=np.ones((1, 2)),
        solutions=np.ones((1, 2)),
        evaluations=1,
        generations=1,
        requested_generations=1,
        completed_generations=1,
        population_size=2,
        seed=1,
        status="completed",
    )
    for field in ("evaluations", "requested_generations", "seed"):
        invalid = dict(values)
        invalid[field] = True
        with pytest.raises(ValueError, match="integer"):
            MoeaResult(**invalid)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("evaluations", -1, "non-negative"),
        ("population_size", 0, "non-negative"),
        ("requested_generations", 0, "positive"),
        ("completed_generations", 2, "requested budget"),
        ("generations", 0, "precede"),
        ("seed", -1, "seed"),
        ("status", "", "required"),
        ("status", " ", "required"),
    ],
)
def test_common_moea_result_rejects_invalid_budget_and_status(field, value, message):
    values = dict(
        front=np.ones((1, 2)),
        solutions=np.ones((1, 2)),
        evaluations=1,
        generations=1,
        requested_generations=1,
        completed_generations=1,
        population_size=2,
        seed=1,
        status="completed",
    )
    values[field] = value
    with pytest.raises(ValueError, match=message):
        MoeaResult(**values)


def test_common_moea_result_rejects_zero_objective_front():
    values = dict(
        front=np.empty((2, 0)),
        solutions=np.ones((2, 2)),
        evaluations=1,
        generations=1,
        requested_generations=1,
        completed_generations=1,
        population_size=2,
        seed=1,
        status="completed",
    )
    with pytest.raises(ValueError, match="front"):
        MoeaResult(**values)


@pytest.mark.parametrize(
    "solutions",
    (np.array([[np.nan, 1.0]]), np.array([[np.inf, 1.0]]), np.array([["a", "b"]])),
)
def test_common_moea_result_rejects_non_numeric_or_non_finite_solutions(solutions):
    with pytest.raises(ValueError, match="solutions"):
        MoeaResult(
            front=np.ones((1, 2)),
            solutions=solutions,
            evaluations=1,
            generations=1,
            requested_generations=1,
            completed_generations=1,
            population_size=1,
            seed=1,
            status="completed",
        )


@pytest.mark.parametrize("field", ("population_size", "generations"))
def test_pymoo_run_config_rejects_boolean_budgets(field):
    values = {"population_size": 2, "generations": 1}
    values[field] = True
    with pytest.raises(ValueError, match="integer"):
        PymooRunConfig(**values)


def test_pymoo_run_config_rejects_non_boolean_duplicate_setting():
    with pytest.raises(ValueError, match="boolean"):
        PymooRunConfig(eliminate_duplicates=1)


def test_moea_capabilities_reject_invalid_objective_bounds():
    from mohh.moea.pymoo_adapter import MoeaCapabilities

    with pytest.raises(ValueError, match="at least min_objectives"):
        MoeaCapabilities(
            "invalid", ("permutation",), min_objectives=3, max_objectives=2
        )
