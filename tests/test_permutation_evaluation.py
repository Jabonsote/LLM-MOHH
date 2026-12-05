"""Integration tests for injected operators and shared evaluation results."""

import numpy as np
import pytest

from mohh.adapters.pymoo_crossover import PermutationCrossover
from mohh.adapters.pymoo_problem import PymooProblem
from mohh.evaluation.contracts import (
    EvaluationContext,
    EvaluationResult,
    validate_result,
)
from mohh.evaluation.permutation import (
    evaluate_permutation_cohort,
    evaluate_permutation_operator,
)
from mohh.moea.contracts import MoeaResult
from mohh.moea.moead import MoeadAdapter, MoeadConfig
from mohh.moea.mutation import NoMutation
from mohh.operators.permutation import cycle_pair, ordered_pair
from mohh.problems.mqap import MQAP
from mohh.ranking.original import rank_evaluations


def _problem(scale: int) -> MQAP:
    distance = np.array([[0, 1, 2], [1, 0, 1], [2, 1, 0]], dtype=np.int64)
    flows = np.array(
        [
            [[0, 1, 2], [1, 0, 1], [2, 1, 0]],
            [[0, 2, 1], [2, 0, 2], [1, 2, 0]],
        ],
        dtype=np.int64,
    )
    return MQAP(distance, flows * scale)


def test_injected_operators_produce_shared_evaluation_contract() -> None:
    context = EvaluationContext("smoke", ("a", "b"), "moead", 7, "g1")
    instances = {"a": _problem(1), "b": _problem(2)}
    config = MoeadConfig(partitions=2, neighbors=2, generations=1)

    def run(operator, problem, seed):
        return MoeadAdapter(PermutationCrossover(operator), NoMutation()).run(
            PymooProblem(problem), config, seed
        )

    first = evaluate_permutation_operator("cx", cycle_pair, instances, context, run)
    second = evaluate_permutation_operator("ox", ordered_pair, instances, context, run)

    assert set(first.fronts) == {"a", "b"}
    assert first.evaluations > 0
    assert first.context == second.context
    assert all(front.shape[1] == 2 for front in first.fronts.values())
    assert set(first.instance_results or {}) == {"a", "b"}

    snapshot = rank_evaluations((first, second))
    assert snapshot.candidate_ids == ("cx", "ox")
    assert set(snapshot.fitness) == {"cx", "ox"}
    assert set(snapshot.instance_ranks) == {"a", "b"}


def test_runner_preflights_all_instances_before_first_moea_call() -> None:
    context = EvaluationContext("smoke", ("a", "b"), "moead", 7, "g1")
    calls = []

    class PreflightRunner:
        def validate_instances(self, instances):
            calls.append(("preflight", tuple(instances)))

        def __call__(self, _operator, _problem, seed):
            calls.append(("run", seed))
            return MoeaResult(
                front=np.ones((1, 2)),
                solutions=np.ones((1, 2)),
                evaluations=1,
                generations=1,
                requested_generations=1,
                completed_generations=1,
                population_size=1,
                seed=seed,
                status="completed",
            )

    evaluate_permutation_operator(
        "candidate",
        cycle_pair,
        {"a": _problem(1), "b": _problem(2)},
        context,
        PreflightRunner(),
    )

    assert calls[0] == ("preflight", ("a", "b"))
    assert [call[0] for call in calls] == ["preflight", "run", "run"]


def test_evaluation_retains_exact_decision_set_and_reference_counts():
    context = EvaluationContext("run", ("a",), "moead", 3, "budget")
    solutions = np.array(
        [[0.12345678901234566, 1.0], [0.12345678901234566, 1.0], [2.0, 3.0]],
        dtype=np.float64,
    )
    front = np.array([[1.0, 2.0], [1.0, 2.0], [2.0, 1.0]])

    result = evaluate_permutation_operator(
        "candidate",
        cycle_pair,
        {"a": _problem(1)},
        context,
        lambda *_: MoeaResult(front, solutions, 1, 1, 1, 1, 3, 3, "completed"),
    )

    details = result.instance_results["a"]
    assert details.solutions.dtype == solutions.dtype
    assert details.solutions.shape == solutions.shape
    assert np.array_equal(details.solutions, solutions)
    assert not details.solutions.flags.writeable
    assert (details.weak_non_dominated, details.unique_solutions) == (3, 2)
    assert details.strong_non_dominated == 2


def test_permutation_cohort_uses_shared_ranking_context():
    context = EvaluationContext("smoke", ("a",), "moead", 7, "g1")
    instances = {"a": _problem(1)}
    config = MoeadConfig(partitions=2, neighbors=2, generations=1)

    def run(operator, problem, seed):
        return MoeadAdapter(PermutationCrossover(operator), NoMutation()).run(
            PymooProblem(problem), config, seed
        )

    snapshot = evaluate_permutation_cohort(
        {"cx": cycle_pair, "ox": ordered_pair}, instances, context, run
    )
    assert snapshot.candidate_ids == ("cx", "ox")
    assert set(snapshot.fitness) == {"cx", "ox"}


def test_evaluation_contract_rejects_incomplete_results():
    context = EvaluationContext("ctx", ("a",), "moead", 1, "budget")
    base = np.ones((1, 2), dtype=float)
    cases = (
        EvaluationResult("candidate", context, {}, 1),
        EvaluationResult("candidate", context, {"a": np.array([1.0, 2.0])}, 1),
        EvaluationResult("candidate", context, {"a": np.array([[np.nan, 1.0]])}, 1),
        EvaluationResult("candidate", context, {"a": base}, 0),
        EvaluationResult("candidate", context, {"a": base}, 1, "failed"),
    )
    for result in cases:
        with pytest.raises(ValueError):
            validate_result(result)


@pytest.mark.parametrize(
    ("status", "reported_seed", "error", "message"),
    (
        ("failed", 7, RuntimeError, "status"),
        ("completed", 99, ValueError, "seed"),
    ),
)
def test_evaluator_rejects_failed_or_misidentified_moea_runs(
    status, reported_seed, error, message
):
    context = EvaluationContext("ctx", ("a",), "moead", 7, "budget")

    def failed_run(_operator, _problem, _seed):
        return MoeaResult(
            front=np.ones((1, 2)),
            solutions=np.ones((1, 2)),
            evaluations=1,
            generations=1,
            requested_generations=1,
            completed_generations=1,
            population_size=1,
            seed=reported_seed,
            status=status,
        )

    with pytest.raises(error, match=message):
        evaluate_permutation_operator(
            "candidate", cycle_pair, {"a": _problem(1)}, context, failed_run
        )


def test_evaluation_result_copies_fronts_and_rejects_dimension_mismatch():
    context = EvaluationContext("ctx", ("a", "b"), "moead", 1, "budget")
    first = np.ones((1, 2), dtype=float)
    result = EvaluationResult(
        "candidate", context, {"a": first, "b": np.ones((1, 2))}, 1
    )
    first[0, 0] = 99
    assert result.fronts["a"][0, 0] == 1
    with pytest.raises(ValueError, match="objective"):
        validate_result(
            EvaluationResult(
                "candidate", context, {"a": np.ones((1, 2)), "b": np.ones((1, 3))}, 1
            )
        )
