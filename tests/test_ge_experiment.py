"""Configured GE use case integration tests."""

import numpy as np
import pytest

from mohh.configuration_models import ComponentConfig
from mohh.evaluation import EvaluationContext
from mohh.experiments import run_configured_ge
from mohh.experiments.ge import moea_budget_id
from mohh.grammar import parse_bnf
from mohh.moea import default_moea_registry
from mohh.problems.mqap import MQAP
from mohh.search.ge import GESearchConfig


def _search_config(**values):
    values.setdefault("reject_duplicate_phenotypes", False)
    return GESearchConfig(**values)


def _inputs(moea_name="moead", parameters=None):
    grammar = parse_bnf("<start> ::= cx | pmx | ox")
    problem = MQAP(
        np.array([[0, 1], [1, 0]]),
        np.array([[[0, 1], [1, 0]], [[0, 2], [2, 0]]]),
    )
    moea_parameters = parameters or {"partitions": 1, "neighbors": 2, "generations": 1}
    context = EvaluationContext(
        "ge-use-case",
        ("train-1",),
        moea_name,
        42,
        moea_budget_id(ComponentConfig(moea_name, moea_parameters)),
    )
    return grammar, {"train-1": problem}, context


@pytest.mark.parametrize(
    "moea_name, parameters",
    [
        ("moead", {"partitions": 1, "neighbors": 2, "generations": 1}),
        ("nsga2", {"population_size": 3, "generations": 1}),
        ("smsemoa", {"population_size": 3, "generations": 1}),
    ],
)
def test_configured_ge_runs_registered_moeas(moea_name, parameters):
    grammar, instances, context = _inputs(moea_name, parameters)
    result = run_configured_ge(
        grammar,
        _search_config(
            population_size=2,
            genome_length=2,
            generations=1,
            tournament_size=1,
            offspring_size=1,
            mutation_probability=0.0,
        ),
        instances,
        context,
        ComponentConfig(moea_name, parameters),
        seed=42,
        registry=default_moea_registry(),
    )

    assert result.search.generations == 1
    assert result.search.objective_evaluations > 0
    assert set(item.candidate_id for item in result.search.population) <= set(
        result.selection_ranking.candidate_ids
    )
    assert result.selection_ranking.evaluation_context == context
    assert set(result.initial_populations) == set(context.instance_ids)
    assert result.initial_populations["train-1"].population.shape[1] == 2
    assert set(result.selection_ranking.fitness) == set(
        result.selection_ranking.candidate_ids
    )


def test_configured_ge_rejects_context_mismatch_before_search():
    grammar, instances, context = _inputs()
    incompatible = EvaluationContext(
        "other",
        ("train-1",),
        "nsga2",
        42,
        moea_budget_id(ComponentConfig("nsga2", {"generations": 1})),
    )

    with pytest.raises(ValueError, match="context"):
        run_configured_ge(
            grammar,
            _search_config(population_size=2, genome_length=2),
            instances,
            incompatible,
            ComponentConfig("moead", {"partitions": 1, "neighbors": 2}),
            seed=42,
        )


def test_configured_ge_rejects_moea_budget_identity_mismatch():
    grammar, instances, context = _inputs()

    with pytest.raises(ValueError, match="budget identity"):
        run_configured_ge(
            grammar,
            _search_config(population_size=2, genome_length=2),
            instances,
            context,
            ComponentConfig(
                "moead", {"partitions": 1, "neighbors": 2, "generations": 2}
            ),
            seed=42,
        )


def test_moea_budget_identity_uses_effective_defaults():
    defaults = moea_budget_id(ComponentConfig("moead", {}))
    explicit = moea_budget_id(
        ComponentConfig("moead", {"partitions": 3, "neighbors": 2, "generations": 3})
    )

    assert defaults == explicit
