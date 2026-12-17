"""Contract regression tests for shared pymoo run and capability settings."""

import numpy as np
import pytest

from mohh.moea.pymoo_contracts import MoeaCapabilities, PymooRunConfig


class _Problem:
    n_var = 2
    n_obj = 2
    representation = "permutation"

    def evaluate(self, solution):  # type: ignore[no-untyped-def]
        return np.array([1.0, 2.0], dtype=np.float64)


class _NoRepresentation(_Problem):
    representation = ""


class _Unsupported(_Problem):
    representation = "binary"


class _FewObjectives(_Problem):
    n_obj = 1


class _ManyObjectives(_Problem):
    n_obj = 3


class _NegativeConstraints(_Problem):
    n_constr = -1


class _Constrained(_Problem):
    n_constr = 1


def test_pymoo_run_config_accepts_valid_values():
    config = PymooRunConfig(
        population_size=2,
        generations=1,
        eliminate_duplicates=False,
        evaluation_budgets=(1, 2),
    )

    assert config.population_size == 2
    assert config.evaluation_budgets == (1, 2)


@pytest.mark.parametrize(
    "values",
    [
        {"population_size": True},
        {"population_size": 1},
        {"generations": 0},
        {"eliminate_duplicates": 1},
        {"evaluation_budgets": "x"},
        {"evaluation_budgets": True},
        {"evaluation_budgets": (0,)},
        {"evaluation_budgets": (True,)},
        {"evaluation_budgets": (2, 1)},
        {"evaluation_budgets": (1, 1)},
    ],
)
def test_pymoo_run_config_rejects_invalid_values(values):
    with pytest.raises(ValueError):
        PymooRunConfig(**values)


@pytest.mark.parametrize(
    "values",
    [
        {"name": "", "representations": ("permutation",)},
        {"name": "   ", "representations": ("permutation",)},
        {"name": "custom", "representations": ()},
        {"name": "custom", "representations": ("",)},
        {"name": "custom", "representations": ("cx", "cx")},
        {"name": "custom", "representations": ("permutation",), "min_objectives": 0},
        {"name": "custom", "representations": ("permutation",), "min_objectives": True},
        {
            "name": "custom",
            "representations": ("permutation",),
            "min_objectives": 2,
            "max_objectives": 1,
        },
        {"name": "custom", "representations": ("permutation",), "max_objectives": True},
        {
            "name": "custom",
            "representations": ("permutation",),
            "supports_constraints": 1,
        },
        {
            "name": "custom",
            "representations": ("permutation",),
            "supports_checkpoints": "yes",
        },
    ],
)
def test_moea_capabilities_rejects_invalid_values(values):
    with pytest.raises(ValueError):
        MoeaCapabilities(**values)


def test_moea_capabilities_validate_accepts_valid_problem():
    capabilities = MoeaCapabilities(
        "nsga2",
        ("permutation",),
        min_objectives=2,
        max_objectives=2,
    )

    capabilities.validate(_Problem())


@pytest.mark.parametrize(
    ("problem", "message"),
    [
        (_NoRepresentation(), "representation must be declared"),
        (_Unsupported(), "does not support representation"),
        (_FewObjectives(), "requires at least"),
        (_ManyObjectives(), "supports at most"),
        (_NegativeConstraints(), "constraint count"),
        (_Constrained(), "does not support constrained"),
    ],
)
def test_moea_capabilities_validate_rejects_problems(problem, message):
    capabilities = MoeaCapabilities(
        "nsga2",
        ("permutation",),
        min_objectives=2,
        max_objectives=2,
    )

    with pytest.raises(ValueError, match=message):
        capabilities.validate(problem)
