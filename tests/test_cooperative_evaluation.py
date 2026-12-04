"""Tests for independent cooperative MOEA evaluation."""

from types import SimpleNamespace

import numpy as np

from mohh.evaluation import EvaluationContext, evaluate_cooperative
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


def _runner(operator, _problem, _seed):
    value = 0.0 if operator is cycle_pair else 1.0
    return SimpleNamespace(front=np.array([[value, value]]), evaluations=1)
