"""Focused contract tests for the generic pymoo adapter."""

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from mohh.moea.pymoo_adapter import (
    MoeaCapabilities,
    PymooMoeaAdapter,
    PymooRunConfig,
    _translate_result,
)


class DummyOperator:
    pass


class BinaryProblem:
    n_var = 2
    n_obj = 2
    representation = "binary"


def make_adapter(factory, config=None, capabilities=None):
    return PymooMoeaAdapter(
        capabilities or MoeaCapabilities("dummy", ("binary",)),
        config or PymooRunConfig(population_size=4, generations=2),
        factory,
        DummyOperator(),
        DummyOperator(),
        DummyOperator(),
    )


def test_run_passes_configuration_and_translates_pymoo_result():
    calls = []
    algorithm = SimpleNamespace(
        n_gen=3,
        evaluator=SimpleNamespace(n_eval=12),
        pop=[1, 2, 3],
    )

    def factory(config, sampling, crossover, mutation):
        calls.append((config, sampling, crossover, mutation))
        return algorithm

    pymoo_result = SimpleNamespace(
        F=[[1.0, 2.0], [2.0, 1.0]], X=[[0, 1], [1, 0]], algorithm=algorithm
    )
    with patch("mohh.moea.pymoo_adapter.minimize", return_value=pymoo_result) as run:
        result = make_adapter(factory).run(BinaryProblem(), seed=7)

    assert len(calls) == 1
    assert calls[0][0].eliminate_duplicates is True
    run.assert_called_once()
    assert run.call_args.args[1] is algorithm
    assert run.call_args.args[2] == ("n_gen", 2)
    assert run.call_args.kwargs == {"seed": 7, "verbose": False}
    assert result.evaluations == 12
    assert result.generations == 3
    assert result.completed_generations == 2
    assert result.population_size == 3


def test_run_captures_evaluated_initial_cohort_without_replacing_callback():
    callback_batches = []
    algorithm = SimpleNamespace(
        n_gen=2,
        evaluator=SimpleNamespace(n_eval=4, callback=callback_batches.append),
        pop=[1, 2],
    )
    initial_x = np.asarray([[0, 1], [1, 0]])
    initial_f = np.asarray([[1.0, 2.0], [2.0, 1.0]])
    population = SimpleNamespace(get=lambda key: {"X": initial_x, "F": initial_f}[key])
    result = SimpleNamespace(F=[[1.0, 2.0]], X=[[0, 1]], algorithm=algorithm)

    def minimize(*args, **kwargs):
        algorithm.evaluator.callback(population)
        algorithm.evaluator.callback(population)
        return result

    with patch("mohh.moea.pymoo_adapter.minimize", side_effect=minimize):
        translated = make_adapter(lambda *_: algorithm).run(BinaryProblem(), seed=4)

    initial_x[0, 0] = 99
    assert translated.initial_population.tolist() == [[0, 1], [1, 0]]
    assert translated.initial_objectives.tolist() == [[1.0, 2.0], [2.0, 1.0]]
    assert callback_batches == [population, population]


def test_run_preserves_false_duplicate_configuration():
    config = PymooRunConfig(
        population_size=2, generations=1, eliminate_duplicates=False
    )
    observed = []
    algorithm = SimpleNamespace(
        n_gen=1, evaluator=SimpleNamespace(n_eval=2), pop=[1, 2]
    )

    def factory(received, *_):
        observed.append(received.eliminate_duplicates)
        return algorithm

    result = SimpleNamespace(F=[[1.0, 1.0]], X=[[0, 1]], algorithm=algorithm)
    with patch("mohh.moea.pymoo_adapter.minimize", return_value=result):
        make_adapter(factory, config).run(BinaryProblem(), seed=1)
    assert observed == [False]


@pytest.mark.parametrize("seed", [-1, 1.0, True])
def test_run_rejects_ambiguous_seed(seed):
    with pytest.raises(ValueError, match="non-negative integer"):
        make_adapter(lambda *_: object()).run(BinaryProblem(), seed=seed)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"population_size": 1}, "at least 2"),
        ({"generations": 0}, "positive"),
        ({"population_size": 2.0}, "integer of at least 2"),
        ({"generations": True}, "integer"),
        ({"eliminate_duplicates": 1}, "boolean"),
    ],
)
def test_run_config_rejects_invalid_branches(kwargs, message):
    with pytest.raises(ValueError, match=message):
        PymooRunConfig(**kwargs)


def test_capabilities_rejects_objective_limits_and_unsupported_problem():
    with pytest.raises(ValueError, match="positive integer"):
        MoeaCapabilities("dummy", ("binary",), min_objectives=0)
    with pytest.raises(ValueError, match="at least min_objectives"):
        MoeaCapabilities("dummy", ("binary",), min_objectives=2, max_objectives=1)
    with pytest.raises(ValueError, match="at most 2"):
        MoeaCapabilities("dummy", ("binary",), max_objectives=2).validate(
            SimpleNamespace(n_obj=3, representation="binary")
        )


def test_capabilities_reject_unsupported_constraints():
    capabilities = MoeaCapabilities("dummy", ("binary",))
    with pytest.raises(ValueError, match="constrained"):
        capabilities.validate(
            SimpleNamespace(n_obj=2, representation="binary", n_constr=1)
        )
    with pytest.raises(ValueError, match="constraint count"):
        capabilities.validate(
            SimpleNamespace(n_obj=2, representation="binary", n_constr=-1)
        )


def test_capabilities_rejects_ambiguous_identity_and_problem_objectives():
    with pytest.raises(ValueError, match="name"):
        MoeaCapabilities(" ", ("binary",))
    with pytest.raises(ValueError, match="unique"):
        MoeaCapabilities("dummy", ("binary", "binary"))
    with pytest.raises(ValueError, match="objective count"):
        MoeaCapabilities("dummy", ("binary",)).validate(
            SimpleNamespace(n_obj=0, representation="binary")
        )


@pytest.mark.parametrize("missing", ["F", "X"])
def test_translate_result_rejects_missing_final_solutions(missing):
    values = {"F": [[1.0, 2.0]], "X": [[0, 1]]}
    values[missing] = None
    result = SimpleNamespace(**values, algorithm=SimpleNamespace())
    with pytest.raises(RuntimeError, match="no final solutions"):
        _translate_result(result, PymooRunConfig(generations=1), seed=3)


def test_translate_result_clamps_internal_generation_counter_at_zero():
    algorithm = SimpleNamespace(n_gen=0, evaluator=SimpleNamespace(n_eval=1), pop=[1])
    result = SimpleNamespace(
        F=np.array([[1.0, 2.0]]), X=np.array([[0, 1]]), algorithm=algorithm
    )
    translated = _translate_result(result, PymooRunConfig(generations=1), seed=3)
    assert translated.completed_generations == 0


@pytest.mark.parametrize("value", [1.5, -1])
def test_translate_result_rejects_invalid_pymoo_counters(value):
    algorithm = SimpleNamespace(
        n_gen=value,
        evaluator=SimpleNamespace(n_eval=1),
        pop=[1],
    )
    result = SimpleNamespace(F=[[1.0, 2.0]], X=[[0, 1]], algorithm=algorithm)
    with pytest.raises(RuntimeError, match="generation counter"):
        _translate_result(result, PymooRunConfig(generations=1), seed=3)
