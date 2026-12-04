"""Integration tests for injected operators and shared evaluation results."""

import numpy as np

from mohh.adapters.pymoo_crossover import PermutationCrossover
from mohh.adapters.pymoo_problem import PymooProblem
from mohh.evaluation.contracts import EvaluationContext
from mohh.evaluation.permutation import evaluate_permutation_operator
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

    snapshot = rank_evaluations((first, second))
    assert snapshot.candidate_ids == ("cx", "ox")
    assert set(snapshot.fitness) == {"cx", "ox"}
    assert set(snapshot.instance_ranks) == {"a", "b"}
