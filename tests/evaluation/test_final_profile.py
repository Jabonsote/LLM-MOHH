"""Tests for the canonical immutable final-evaluation profile."""

import json
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType, SimpleNamespace

import numpy as np
import pytest

from mohh.evaluation.final import (
    FinalObservation,
    buildable_frame_ids,
    evaluate_final_budget_series,
    evaluate_final_frame,
    evaluate_final_frames,
)
from mohh.evaluation.final_plan import FinalEvaluationCell, FinalEvaluationPlan
from mohh.evaluation.final_plan_contracts import PlannedEvaluator
from mohh.experiments._configured_final_publication import (
    _complete_frames,
    _group_benchmark_observations,
)
from mohh.experiments.final_evaluation import publish_final_evaluation_series
from mohh.experiments.final_operator_resolver import build_final_operator_resolver
from mohh.experiments.final_run_config import parse_final_run_config
from mohh.experiments.final_run_setup_evaluators import resolve_final_evaluators
from mohh.experiments.store import ExperimentStore
from mohh.moea.composition import default_moea_registry
from mohh.moea.profile import (
    FINAL_BUDGETS,
    FINAL_CROSSOVER_PROBABILITY,
    FINAL_GENERATIONS,
    FINAL_MUTATION_ID,
    FINAL_MUTATION_PROBABILITY,
    FINAL_N_EXPERIMENTS,
    FINAL_POPULATION_SIZE,
    FINAL_SEEDS,
    FINAL_SOLVERS,
    canonical_final_budgets_payload,
    canonical_final_evaluators,
    canonical_final_repetitions,
    final_evaluation_payload,
    moead_profile_payload,
)

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
EXPECTED_SOLVERS = ["moead", "nsga2", "smsemoa", "rvea", "nsga3"]
EXPECTED_BUDGETS = {
    "nominal-evaluations-10k": 10500,
    "nominal-evaluations-30k": 31500,
    "nominal-evaluations-50k": 52500,
}


def _final_config_mapping() -> dict:
    return {
        "dataset_root": "datasets/kc",
        "manifest_path": "manifests/kc.json",
        "dataset_split": "test",
        "instance_ids": ["kc-1"],
        "candidates": [
            {
                "candidate_id": "ge",
                "method": "ge",
                "operator_id": "ge",
                "operator_artifact_id": "artifact-ge",
                "generator_moea_id": "moead",
                "representative": "Best",
            },
            {
                "candidate_id": "cx",
                "method": "cx",
                "operator_id": "cx",
                "operator_artifact_id": "trusted-classical-cx-v1",
            },
            {
                "candidate_id": "pmx",
                "method": "pmx",
                "operator_id": "pmx",
                "operator_artifact_id": "trusted-classical-pmx-v1",
            },
            {
                "candidate_id": "ox",
                "method": "ox",
                "operator_id": "ox",
                "operator_artifact_id": "trusted-classical-ox-v1",
            },
        ],
        "evaluators": canonical_final_evaluators(),
        "repetitions": canonical_final_repetitions(),
        "budgets": canonical_final_budgets_payload(),
        "sampling_configuration_id": "morales-random-keys-seeded-v1",
        "paired_initial_population": True,
        "provenance": {"campaign": "test"},
    }


def test_canonical_constants_match_contract():
    assert list(FINAL_SOLVERS) == EXPECTED_SOLVERS
    assert FINAL_N_EXPERIMENTS == 31
    assert FINAL_SEEDS == tuple(range(31))
    assert dict(FINAL_BUDGETS) == EXPECTED_BUDGETS
    assert FINAL_POPULATION_SIZE == 105
    assert FINAL_GENERATIONS == 500
    assert FINAL_GENERATIONS >= max(
        evaluations // FINAL_POPULATION_SIZE
        for evaluations in EXPECTED_BUDGETS.values()
    )
    assert FINAL_MUTATION_ID == "none"
    assert FINAL_MUTATION_PROBABILITY == 0.0
    assert FINAL_CROSSOVER_PROBABILITY == 1.0


def test_benchmark_observations_are_indexed_once_by_budget_and_candidate():
    first = SimpleNamespace(budget_id="b2", candidate_id="cx", marker=1)
    second = SimpleNamespace(budget_id="b1", candidate_id="ge", marker=2)
    third = SimpleNamespace(budget_id="b2", candidate_id="cx", marker=3)

    grouped = _group_benchmark_observations((first, second, third))

    assert tuple(grouped) == ("b2", "b1")
    assert [item.marker for item in grouped["b2"]["cx"]] == [1, 3]
    assert [item.marker for item in grouped["b1"]["ge"]] == [2]


def test_canonical_profile_is_immutable():
    assert isinstance(FINAL_BUDGETS, MappingProxyType)
    with pytest.raises(TypeError):
        FINAL_BUDGETS["other"] = 1  # type: ignore[index]
    assert isinstance(FINAL_SOLVERS, tuple)
    assert isinstance(FINAL_SEEDS, tuple)


def test_canonical_evaluators_match_parser_schema_and_values():
    evaluators = canonical_final_evaluators()
    assert [item["evaluator_moea_id"] for item in evaluators] == EXPECTED_SOLVERS
    for item in evaluators:
        assert set(item) == {
            "evaluator_moea_id",
            "parameters",
            "mutation_id",
            "mutation_probability",
            "crossover_probability",
        }
        assert item["mutation_id"] == "none"
        assert item["mutation_probability"] == 0.0
        assert item["crossover_probability"] == 1.0
        assert item["parameters"]["population_size"] == 105
        assert item["parameters"]["generations"] == 500
    by_id = {item["evaluator_moea_id"]: item for item in evaluators}
    assert by_id["moead"]["parameters"]["direction_method"] == "energy"
    # NSGA-III/RVEA directions are resolved at run time (shape depends on
    # n_obj); their JSON parameters must not pin a concrete matrix.
    assert "reference_directions" not in by_id["nsga3"]["parameters"]
    assert "reference_directions" not in by_id["rvea"]["parameters"]


def test_sms_emoa_can_be_excluded_only_from_scaled_hard_instances():
    instances = [
        "generated:lhs_k3_uni_01_n46_rho+0.1126",
        "generated:scaled_n100_uni_k4_rho+0.0000",
        "generated:scaled_n100_uni_k10_rho+0.0000",
    ]
    evaluators = canonical_final_evaluators(instances)
    sms = next(item for item in evaluators if item["evaluator_moea_id"] == "smsemoa")
    assert sms["exclude_instance_ids"] == sorted(instances[1:])
    assert all(
        "exclude_instance_ids" not in item
        for item in evaluators
        if item["evaluator_moea_id"] != "smsemoa"
    )
    config = _final_config_mapping()
    config["instance_ids"] = instances
    config["evaluators"] = evaluators
    parsed = parse_final_run_config(config)
    assert parsed.evaluators[-1].applies_to(instances[0])


def test_canonical_budgets_checkpoint_at_generations_100_300_500():
    payload = canonical_final_budgets_payload()
    assert [item["evaluations"] for item in payload] == [10500, 31500, 52500]
    assert [item["evaluations"] // FINAL_POPULATION_SIZE for item in payload] == [
        100,
        300,
        500,
    ]
    assert final_evaluation_payload()["checkpoint_generations"] == {
        "nominal-evaluations-10k": 100,
        "nominal-evaluations-30k": 300,
        "nominal-evaluations-50k": 500,
    }


def test_canonical_repetitions_default_and_overrides():
    default = canonical_final_repetitions()
    assert len(default) == 31
    assert [item["seed"] for item in default] == list(range(31))
    assert [item["repetition"] for item in default] == list(range(31))
    override = canonical_final_repetitions(first_seed=1000, repetitions=3)
    assert override == [
        {"repetition": 0, "seed": 1000},
        {"repetition": 1, "seed": 1001},
        {"repetition": 2, "seed": 1002},
    ]


def test_evaluator_parameters_resolve_in_registry_for_all_solvers():
    registry = default_moea_registry()
    budgets = tuple(sorted(EXPECTED_BUDGETS.values()))
    for item in canonical_final_evaluators():
        parameters = {**item["parameters"], "evaluation_budgets": budgets}
        config = registry.resolve_config(item["evaluator_moea_id"], parameters)
        assert config.population_size == 105
        assert config.generations == 500


def test_strict_parser_accepts_canonical_config_with_ox():
    config = parse_final_run_config(_final_config_mapping())
    assert [item.evaluator_moea_id for item in config.evaluators] == EXPECTED_SOLVERS
    assert [item.seed for item in config.repetitions] == list(range(31))
    assert [item.evaluations for item in config.budgets] == [10500, 31500, 52500]
    assert "ox" in {item.method for item in config.candidates}
    resolved = resolve_final_evaluators(config, default_moea_registry())
    assert [item.definition.evaluator_moea_id for item in resolved] == EXPECTED_SOLVERS
    assert all(item.algorithm.population_size == 105 for item in resolved)
    assert all(item.algorithm.generations == 500 for item in resolved)


def test_ox_resolves_to_trusted_permutation_pair():
    mapping = _final_config_mapping()
    mapping["candidates"] = [
        item for item in mapping["candidates"] if item["method"] == "ox"
    ]
    config = parse_final_run_config(mapping)
    resolver = build_final_operator_resolver(config.candidates)
    ox = config.candidates[0]
    operator = resolver(ox)
    first = np.array([0, 1, 2, 3, 4])
    second = np.array([4, 3, 2, 1, 0])
    children = operator(first, second, np.random.default_rng(0))
    assert len(children) == 2
    for child in children:
        assert sorted(child.tolist()) == [0, 1, 2, 3, 4]


def test_buildable_frame_ids_skip_llamea_frames_without_llamea():
    assert buildable_frame_ids({"ge", "cx", "pmx", "ox"}) == ("ge_vs_classics",)
    assert set(buildable_frame_ids({"ge", "llamea", "cx", "pmx"})) == {
        "ge_vs_classics",
        "llamea_vs_classics",
        "llamea_vs_ge",
        "all",
    }
    assert buildable_frame_ids({"cx", "pmx"}) == ()


def _observation(candidate, method, instance, offset):
    return FinalObservation(
        candidate,
        method,
        instance,
        sha256(instance.encode()).hexdigest(),
        "synthetic",
        0,
        f"{candidate}-{instance}-0",
        500,
        "moead-v1",
        "budget-1",
        1,
        4,
        1,
        4,
        np.asarray([[offset, 5.0 - offset], [offset + 0.5, 4.0 - offset]]),
    )


def _ge_only_observations():
    participants = (
        ("ge-best", "ge", 0.0),
        ("cx", "cx", 2.0),
        ("pmx", "pmx", 3.0),
        ("ox", "ox", 4.0),
    )
    return tuple(
        _observation(candidate, method, f"instance-{index}", offset)
        for candidate, method, offset in participants
        for index in range(2)
    )


class _Design:
    def __init__(self, plan):
        self.plan = plan


def test_complete_frames_publishes_ge_frame_and_skips_llamea_frames(tmp_path):
    observations = _ge_only_observations()
    frames = _complete_frames(observations, _Design(None))  # type: ignore[arg-type]
    assert set(frames) == {("budget-1", "ge_vs_classics")}
    # Strict all-frames evaluation still refuses the GE-only cohort.
    with pytest.raises(ValueError, match="llamea"):
        evaluate_final_frames(observations)
    run = ExperimentStore(tmp_path).create_run(
        {"protocol": "final-profile-ge-only"}, {"dataset": "synthetic"}, seed=1
    )
    records = publish_final_evaluation_series(
        run, observations, frames, allow_missing_frames=True
    )
    assert len(records) == 1
    payload = json.loads((run.directory / records[0]["path"]).read_text())
    assert payload["frame_id"] == "ge_vs_classics"
    # A hand-made incomplete series is still rejected without the opt-in.
    run2 = ExperimentStore(tmp_path).create_run(
        {"protocol": "final-profile-ge-only-strict"}, {"dataset": "synthetic"}, seed=2
    )
    with pytest.raises(ValueError, match="missing participant families"):
        publish_final_evaluation_series(run2, observations, frames)


def test_only_buildable_series_matches_strict_series_for_full_cohorts():
    participants = (
        ("ge-best", "ge", 0.0),
        ("llm-best", "llamea", 1.0),
        ("cx", "cx", 2.0),
        ("pmx", "pmx", 3.0),
        ("ox", "ox", 4.0),
    )
    observations = tuple(
        _observation(candidate, method, f"instance-{index}", offset)
        for candidate, method, offset in participants
        for index in range(2)
    )
    strict = evaluate_final_budget_series(observations)
    buildable = evaluate_final_budget_series(observations, only_buildable=True)
    assert set(buildable) == set(strict)
    assert len(buildable) == 4


def test_profile_json_and_payload_document_final_evaluation():
    profile = json.loads(
        (REPOSITORY_ROOT / "configs/moead-profile.json").read_text(encoding="utf-8")
    )
    block = profile["final_evaluation"]
    payload = final_evaluation_payload()
    assert block["solvers"] == EXPECTED_SOLVERS
    assert block["n_experiments"] == 31
    assert block["seeds"] == list(range(31))
    assert block["budgets"] == EXPECTED_BUDGETS
    assert block["population_size"] == 105
    assert block["generations"] == 500
    assert block["classical_operators"] == ["cx", "pmx", "ox"]
    assert block["frames"] == payload["frames"]
    assert "105" in block["fairness"]
    assert moead_profile_payload()["final_evaluation"] == payload


def test_ge_only_plan_validates_and_builds_ge_frame():
    """A GE-only declared matrix is a valid plan (no LLaMEA cells needed)."""
    evaluator = PlannedEvaluator(
        "moead",
        {
            "population_size": 4,
            "mutation_id": "none",
            "crossover_probability": 1.0,
            "mutation_probability": 0.0,
        },
    )
    methods = ("ge", "cx", "pmx", "ox")
    cells = tuple(
        FinalEvaluationCell(
            candidate_id=method,
            method=method,
            evaluator_moea_id=evaluator.evaluator_moea_id,
            evaluation_configuration_id=evaluator.evaluation_configuration_id,
            instance_id="instance-1",
            repetition_id=0,
            budget_id="budget-1",
            operator_artifact_id=f"operator-{method}",
            generator_moea_id="moead" if method == "ge" else None,
            generator_model_id=None,
            representative="Best" if method == "ge" else None,
            mutation_id="none",
            crossover_probability=1.0,
            mutation_probability=0.0,
        )
        for method in methods
    )
    plan = FinalEvaluationPlan(
        cells,
        (evaluator,),
        "test",
        {"instance-1": sha256(b"instance-1").hexdigest()},
    )
    observations = tuple(
        FinalObservation(
            candidate_id=cell.candidate_id,
            method=cell.method,
            instance_id=cell.instance_id,
            instance_sha256=plan.instance_sha256[cell.instance_id],
            dataset_split=plan.dataset_split,
            repetition=cell.repetition_id,
            run_id=f"{cell.method}-0",
            seed=0,
            evaluator_moea_id=cell.evaluator_moea_id,
            evaluation_configuration_id=cell.evaluation_configuration_id,
            operator_artifact_id=cell.operator_artifact_id,
            mutation_id="none",
            crossover_probability=1.0,
            mutation_probability=0.0,
            generator_moea_id=cell.generator_moea_id,
            representative=cell.representative,
            budget_id=cell.budget_id,
            requested_generations=1,
            objective_evaluations=4,
            completed_generations=1,
            population_size=4,
            front=np.asarray([[0.0, 2.0], [1.0, 1.0], [2.0, 0.0]]),
            initial_population=np.asarray(
                [[0, 1], [1, 0], [2, 3], [3, 2]], dtype=np.int64
            ),
            initial_objectives=np.asarray(
                [[0.0, 2.0], [1.0, 1.0], [2.0, 0.0], [1.5, 1.5]]
            ),
            initial_population_group_id="cohort-0",
            sampling_configuration_id="fixed-v1",
            sampling_seed=0,
        )
        for cell in cells
    )
    frame = evaluate_final_frame(observations, "ge_vs_classics", plan=plan)
    assert set(frame.candidate_ids) == {"ge", "cx", "pmx", "ox"}
    frames = _complete_frames(observations, _Design(plan))  # type: ignore[arg-type]
    assert set(frames) == {("budget-1", "ge_vs_classics")}
