"""Configured GE use case integration tests."""

import hashlib
from dataclasses import replace

import numpy as np
import pytest

from mohh.configuration.models import ComponentConfig
from mohh.evaluation import (
    EvaluationContext,
    InitialPopulationCohort,
    InitialPopulationPlan,
    evaluate_permutation_operator,
)
from mohh.experiments import build_configured_moea_runner, run_configured_ge
from mohh.experiments.ge import moea_budget_id, resume_configured_ge
from mohh.grammar import parse_bnf
from mohh.moea import default_moea_registry
from mohh.operators.permutation import cycle_pair
from mohh.problems.mqap import MQAP
from mohh.search.ge import GESearchConfig


def _search_config(**values):
    values.setdefault("population_size", 6)
    values.setdefault("genome_length", 16)
    values.setdefault("generations", 2)
    values.setdefault("offspring_size", 2)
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


def _population_plan(decisions=None, *, split="train", seed=42, repetition=0):
    problem_hash = _inputs()[1]["train-1"].content_sha256
    cohort = InitialPopulationCohort(
        "train-1",
        problem_hash,
        np.asarray(decisions if decisions is not None else [[0, 1], [1, 0]]),
    )
    return InitialPopulationPlan(
        split,
        repetition,
        "paired-design-v1",
        "fixed-v1",
        "fixed-config-v1",
        seed,
        {cohort.instance_id: cohort},
    )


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
            ComponentConfig(
                "moead", {"partitions": 1, "neighbors": 2, "generations": 1}
            ),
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


def test_configured_ge_uses_and_reports_shared_initial_population_plan():
    grammar, instances, context = _inputs()
    plan = _population_plan()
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
        ComponentConfig("moead", {"partitions": 1, "neighbors": 2, "generations": 1}),
        seed=42,
        population_plan=plan,
        search_split="train",
        repetition=0,
    )

    assert result.initial_population_plan_id == plan.plan_id
    np.testing.assert_array_equal(
        result.initial_populations["train-1"].population,
        plan.cohorts["train-1"].decisions,
    )


def test_shared_llamea_evaluator_runner_uses_the_same_planned_population():
    _, instances, context = _inputs()
    plan = _population_plan()
    runner = build_configured_moea_runner(
        ComponentConfig("moead", {"partitions": 1, "neighbors": 2, "generations": 1}),
        population_plan=plan,
        search_split="train",
        experiment_seed=42,
        repetition=0,
    )

    result = evaluate_permutation_operator(
        "operator-1", cycle_pair, instances, context, runner
    )

    np.testing.assert_array_equal(
        result.initial_populations["train-1"].population,
        plan.cohorts["train-1"].decisions,
    )


def test_configured_runner_reuses_successful_instance_preflight(monkeypatch):
    _, instances, _ = _inputs()
    plan = _population_plan()
    runner = build_configured_moea_runner(
        ComponentConfig("moead", {"partitions": 1, "neighbors": 2, "generations": 1}),
        population_plan=plan,
        search_split="train",
        experiment_seed=42,
        repetition=0,
    )
    calls = 0

    def validate(*_args, **_kwargs):
        nonlocal calls
        calls += 1

    monkeypatch.setattr(
        "mohh.experiments.moea_runner.validate_plan_instances", validate
    )
    runner.validate_instances(instances)
    runner.validate_instances(instances)

    assert calls == 1


def test_configured_runner_reuses_bound_instance_runner(monkeypatch):
    _, instances, _ = _inputs()
    plan = _population_plan()
    runner = build_configured_moea_runner(
        ComponentConfig("moead", {"partitions": 1, "neighbors": 2, "generations": 1}),
        population_plan=plan,
        search_split="train",
        experiment_seed=42,
        repetition=0,
    )
    original = __import__(
        "mohh.experiments.moea_runner", fromlist=["sampling_for_instance"]
    ).sampling_for_instance
    calls = 0

    def sampling(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr("mohh.experiments.moea_runner.sampling_for_instance", sampling)
    first = runner.for_instance("train-1", instances["train-1"])
    second = runner.for_instance("train-1", instances["train-1"])

    assert first is second
    assert calls == 1


@pytest.mark.parametrize(
    ("split", "search_split", "seed", "repetition", "error"),
    [
        ("test", "test", 42, 0, "training split"),
        ("train", "validation", 42, 0, "training split"),
        ("train", "train", 41, 0, "seed"),
        ("train", "train", 42, 1, "repetition"),
    ],
)
def test_configured_ge_rejects_incompatible_population_plan(
    split, search_split, seed, repetition, error
):
    grammar, instances, context = _inputs()
    plan = _population_plan(split=split)
    with pytest.raises(ValueError, match=error):
        run_configured_ge(
            grammar,
            _search_config(population_size=2, genome_length=2),
            instances,
            context,
            ComponentConfig(
                "moead", {"partitions": 1, "neighbors": 2, "generations": 1}
            ),
            seed=seed,
            population_plan=plan,
            search_split=search_split,
            repetition=repetition,
        )


def test_configured_ge_rejects_population_plan_for_wrong_instance_content():
    grammar, instances, context = _inputs()
    plan = _population_plan()
    cohort = plan.cohorts["train-1"]
    wrong_cohort = InitialPopulationCohort(
        "train-1", hashlib.sha256(b"changed-instance").hexdigest(), cohort.decisions
    )
    plan = InitialPopulationPlan(
        plan.split,
        plan.repetition,
        plan.design_id,
        plan.sampler_id,
        plan.sampling_config_id,
        plan.seed,
        {"train-1": wrong_cohort},
    )

    with pytest.raises(ValueError, match="problem content"):
        run_configured_ge(
            grammar,
            _search_config(population_size=2, genome_length=2),
            instances,
            context,
            ComponentConfig(
                "moead", {"partitions": 1, "neighbors": 2, "generations": 1}
            ),
            seed=42,
            population_plan=plan,
            search_split="train",
            repetition=0,
        )


@pytest.mark.parametrize(
    ("decisions", "message"),
    [
        ([[0.0, 1.0], [1.0, 0.0]], "integer dtype"),
        ([[0, 0], [1, 0]], "invalid permutations"),
        ([[0, 1]], "population size"),
        ([[0, 1, 2], [2, 1, 0]], "width"),
    ],
)
def test_configured_runner_rejects_incompatible_plan_before_moea(decisions, message):
    _, instances, _ = _inputs()
    plan = _population_plan(decisions)
    runner = build_configured_moea_runner(
        ComponentConfig("moead", {"partitions": 1, "neighbors": 2, "generations": 1}),
        population_plan=plan,
        search_split="train",
        experiment_seed=42,
        repetition=0,
    )

    with pytest.raises(ValueError, match=message):
        runner.for_instance("train-1", instances["train-1"])


def test_configured_ge_resume_rejects_a_different_population_plan():
    grammar, instances, context = _inputs()
    plan = _population_plan()
    config = _search_config(
        population_size=2,
        genome_length=2,
        generations=2,
        tournament_size=1,
        offspring_size=1,
        mutation_probability=0.0,
    )
    snapshots = []
    run_configured_ge(
        grammar,
        config,
        instances,
        context,
        ComponentConfig("moead", {"partitions": 1, "neighbors": 2, "generations": 1}),
        seed=42,
        population_plan=plan,
        search_split="train",
        repetition=0,
        on_generation=snapshots.append,
    )
    changed_plan = _population_plan([[1, 0], [0, 1]])

    with pytest.raises(ValueError, match="population plan does not match"):
        resume_configured_ge(
            grammar,
            replace(config, generations=3),
            snapshots[-1],
            instances,
            context,
            ComponentConfig(
                "moead", {"partitions": 1, "neighbors": 2, "generations": 1}
            ),
            seed=42,
            population_plan=changed_plan,
            search_split="train",
            repetition=0,
        )


def test_moea_budget_identity_uses_effective_defaults():
    defaults = moea_budget_id(ComponentConfig("moead", {}))
    explicit = moea_budget_id(
        ComponentConfig(
            "moead",
            {
                "population_size": 105,
                "direction_method": "energy",
                "generations": 500,
                "neighbors": 10,
                "prob_neighbor_mating": 0.9,
                "mutation_enabled": False,
                "mutation_probability": 0.0,
            },
        )
    )

    assert defaults == explicit
