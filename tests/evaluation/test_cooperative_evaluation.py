"""Tests for independent cooperative MOEA evaluation."""

from types import SimpleNamespace

import numpy as np
import pytest

from mohh.evaluation import (
    EvaluationContext,
    evaluate_cooperative,
    evaluate_permutation_cohort,
)
from mohh.moea.contracts import MoeaResult
from mohh.operators.permutation import cycle_pair, ordered_pair


def test_cooperative_evaluation_keeps_snapshots_independent():
    contexts = {
        "moead": (EvaluationContext("a", ("i",), "moead", 1, "b"), _runner),
        "nsga2": (EvaluationContext("b", ("i",), "nsga2", 1, "b"), _runner),
    }
    result = evaluate_cooperative(
        {"cx": cycle_pair, "ox": ordered_pair},
        {"i": SimpleNamespace(n_var=2, n_obj=2)},
        contexts,
    )
    assert set(result.snapshots) == {"moead", "nsga2"}
    assert result.snapshots["moead"].evaluation_context is not None
    assert set(result.fitness) == {"cx", "ox"}


def test_single_cooperative_context_matches_individual_evaluation():
    context = EvaluationContext("a", ("i",), "moead", 1, "b")
    candidates = {"cx": cycle_pair, "ox": ordered_pair}
    instances = {"i": SimpleNamespace(n_var=2, n_obj=2)}
    individual = evaluate_permutation_cohort(candidates, instances, context, _runner)
    cooperative = evaluate_cooperative(
        candidates, instances, {"moead": (context, _runner)}
    )
    assert cooperative.fitness == individual.fitness


def test_cooperative_result_rejects_inconsistent_aggregation():
    contexts = {"moead": (EvaluationContext("a", ("i",), "moead", 1, "b"), _runner)}
    with pytest.raises(ValueError, match="finite"):
        evaluate_cooperative(
            {"cx": cycle_pair, "ox": ordered_pair},
            {"i": SimpleNamespace(n_var=2, n_obj=2)},
            contexts,
            aggregate=lambda _snapshots: {"cx": float("nan"), "ox": 1.0},
        )


def _runner(operator, _problem, seed):
    value = 0.0 if operator is cycle_pair else 1.0
    return MoeaResult(
        front=np.array([[value, value]]),
        solutions=np.array([[0, 1]]),
        evaluations=1,
        generations=1,
        requested_generations=1,
        completed_generations=1,
        population_size=1,
        seed=seed,
        status="completed",
    )
