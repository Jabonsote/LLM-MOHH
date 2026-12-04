"""Tests for the common execution contract around MOEA/D."""

import numpy as np
import pytest

from mohh.adapters.pymoo_crossover import PermutationCrossover
from mohh.moea import MoeadContractAdapter, MoeadRunConfig
from mohh.moea.contracts import MoeaResult
from mohh.moea.moead_contract import moead_adapter
from mohh.moea.mutation import NoMutation
from mohh.moea.pymoo_adapter import PymooRunConfig
from mohh.operators.permutation import permutation_pair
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


def test_moead_registry_factory_rejects_generic_run_config():
    with pytest.raises(TypeError, match="MoeadRunConfig"):
        moead_adapter(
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
        with pytest.raises(ValueError, match="integers"):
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
    with pytest.raises(ValueError, match="integers"):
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
