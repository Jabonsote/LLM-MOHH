"""Validation tests for the immutable final-run JSON contract."""

from collections.abc import Callable, Mapping
from copy import deepcopy
from types import SimpleNamespace
from typing import Any

import pytest

from mohh.evaluation.final_plan_contracts import PlannedEvaluator
from mohh.experiments.final_run_config import parse_final_run_config
from mohh.experiments.final_run_setup_contracts import ResolvedFinalEvaluator
from mohh.experiments.final_run_setup_validation import validate_paired_populations
from mohh.moea.pymoo_contracts import PymooRunConfig


def _mapping() -> dict[str, Any]:
    return {
        "dataset_root": "datasets/kc",
        "manifest_path": "manifests/kc.json",
        "dataset_split": "test",
        "instance_ids": ["kc-1", "kc-2"],
        "candidates": [
            {
                "candidate_id": "candidate-ge",
                "method": "ge",
                "operator_id": "operator-ge",
                "operator_artifact_id": "artifact-ge",
                "generator_moea_id": "moead",
                "representative": "Best",
            },
            {
                "candidate_id": "candidate-cx",
                "method": "cx",
                "operator_id": "cx",
                "operator_artifact_id": "artifact-cx",
            },
        ],
        "evaluators": [
            {
                "evaluator_moea_id": "nsga2",
                "parameters": {"population_size": 8, "nested": {"flag": True}},
                "mutation_id": "none",
                "mutation_probability": 0.0,
                "crossover_probability": 0.9,
            },
            {
                "evaluator_moea_id": "moead",
                "parameters": {"population_size": 8},
                "mutation_id": "swap",
                "mutation_probability": 0.2,
                "crossover_probability": 1,
            },
        ],
        "repetitions": [{"repetition": 0, "seed": 11}, {"repetition": 1, "seed": 12}],
        "budgets": [
            {"budget_id": "small", "evaluations": 80},
            {"budget_id": "large", "evaluations": 160},
        ],
        "sampling_configuration_id": "permutation-random-unique-v1",
        "paired_initial_population": True,
        "provenance": {"source_commit": "abc123", "details": ["run", 1]},
    }


def test_from_mapping_builds_typed_immutable_contracts() -> None:
    source = _mapping()
    config = parse_final_run_config(source)

    assert config.dataset_split == "test"
    assert config.instance_ids == ("kc-1", "kc-2")
    assert config.candidates[0].generator_moea_id == "moead"
    assert config.candidates[1].generator_model_id is None
    assert config.evaluators[1].mutation_id == "swap"
    assert config.evaluators[1].crossover_probability == 1.0
    assert config.repetitions[0].seed == 11
    assert config.budgets[1].evaluations == 160
    with pytest.raises(TypeError):
        config.evaluators[0].parameters["population_size"] = 9  # type: ignore[index]
    with pytest.raises(TypeError):
        config.evaluators[0].parameters["nested"]["flag"] = False  # type: ignore[index]
    with pytest.raises(TypeError):
        config.provenance["source_commit"] = "changed"  # type: ignore[index]
    source["evaluators"][0]["parameters"]["nested"]["flag"] = False
    nested = config.evaluators[0].parameters["nested"]
    assert isinstance(nested, Mapping)
    assert nested["flag"] is True


def test_distinct_candidates_may_reference_the_same_operator_artifact() -> None:
    source = _mapping()
    source["candidates"][1]["operator_artifact_id"] = "artifact-ge"

    config = parse_final_run_config(source)

    assert config.candidates[0].candidate_id != config.candidates[1].candidate_id
    assert (
        config.candidates[0].operator_artifact_id
        == config.candidates[1].operator_artifact_id
    )


def test_configuration_accepts_seeded_morales_random_keys_sampler():
    source = _mapping()
    source["sampling_configuration_id"] = "morales-random-keys-seeded-v1"

    config = parse_final_run_config(source)

    assert config.sampling_configuration_id == "morales-random-keys-seeded-v1"


def test_paired_setup_accepts_evaluators_with_different_population_sizes():
    config = parse_final_run_config(_mapping())
    evaluators = tuple(
        ResolvedFinalEvaluator(
            definition,
            PymooRunConfig(population_size=8 + index, generations=2),
            f"configuration-{index}",
            PlannedEvaluator(definition.evaluator_moea_id, {}),
        )
        for index, definition in enumerate(config.evaluators)
    )

    validate_paired_populations(
        config,
        evaluators,
        {"kc-1": (SimpleNamespace(n_obj=2), "instance-sha256")},
    )


@pytest.mark.parametrize(
    "change, message",
    [
        ({"unknown": True}, "unknown fields"),
        ({"dataset_split": "train"}, "dataset_split"),
        ({"instance_ids": []}, "nonempty list"),
        ({"sampling_configuration_id": " "}, "nonempty string"),
        ({"paired_initial_population": 1}, "boolean"),
    ],
)
def test_from_mapping_rejects_invalid_root_fields(
    change: dict[str, Any], message: str
) -> None:
    values = {**_mapping(), **change}
    with pytest.raises(ValueError, match=message):
        parse_final_run_config(values)


@pytest.mark.parametrize(
    "change, message",
    [
        ({"extra": "no"}, "unknown fields"),
        ({"method": "other"}, "method"),
        ({"operator_id": ""}, "nonempty string"),
        ({"generator_model_id": 7}, "nonempty string"),
    ],
)
def test_candidate_schema_is_strict(change: dict[str, Any], message: str) -> None:
    values = _mapping()
    values["candidates"][0].update(change)
    with pytest.raises(ValueError, match=message):
        parse_final_run_config(values)


def test_candidate_schema_rejects_missing_required_fields() -> None:
    values = _mapping()
    del values["candidates"][0]["candidate_id"]
    with pytest.raises(ValueError, match="missing fields"):
        parse_final_run_config(values)


@pytest.mark.parametrize(
    "field, replacement, message",
    [
        ("mutation_id", "invert", "mutation_id"),
        ("mutation_probability", True, "between 0 and 1"),
        ("mutation_probability", 1.01, "between 0 and 1"),
        ("crossover_probability", float("nan"), "between 0 and 1"),
        ("parameters", [], "must be an object"),
    ],
)
def test_evaluator_schema_rejects_bad_values(
    field: str, replacement: Any, message: str
) -> None:
    values = _mapping()
    values["evaluators"][0][field] = replacement
    with pytest.raises(ValueError, match=message):
        parse_final_run_config(values)


@pytest.mark.parametrize(
    "collection, mutate, message",
    [
        (
            "instance_ids",
            lambda values: values["instance_ids"].append("kc-1"),
            "instance_ids must be unique",
        ),
        (
            "candidates",
            lambda values: values["candidates"].append(
                deepcopy(values["candidates"][0])
            ),
            "candidate candidate_ids must be unique",
        ),
        (
            "evaluators",
            lambda values: values["evaluators"].append(
                deepcopy(values["evaluators"][0])
            ),
            "duplicate configuration combination",
        ),
        (
            "repetitions",
            lambda values: values["repetitions"].append({"repetition": 0, "seed": 19}),
            "repetition IDs must be unique",
        ),
        (
            "budgets",
            lambda values: values["budgets"].append(
                {"budget_id": "other", "evaluations": 80}
            ),
            "budget evaluations must be unique",
        ),
    ],
)
def test_duplicate_ids_and_combinations_are_rejected(
    collection: str, mutate: Callable[[dict[str, Any]], None], message: str
) -> None:
    values = _mapping()
    mutate(values)
    with pytest.raises(ValueError, match=message):
        parse_final_run_config(values)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda values: values.update(api_key="secret"),
        lambda values: values["provenance"].update({"client_secret": "secret"}),
        lambda values: values["evaluators"][0]["parameters"].update(
            {"nested": {"Authorization": "secret"}}
        ),
    ],
)
def test_secrets_are_rejected_anywhere_in_configuration(
    mutate: Callable[[dict[str, Any]], None],
) -> None:
    values = _mapping()
    mutate(values)
    with pytest.raises(ValueError, match="secrets"):
        parse_final_run_config(values)


@pytest.mark.parametrize(
    "collection, entry, message",
    [
        ("candidates", [], "nonempty list"),
        ("evaluators", [], "nonempty list"),
        ("repetitions", [], "nonempty list"),
        ("budgets", [], "nonempty list"),
    ],
)
def test_experiment_dimensions_must_be_nonempty(
    collection: str, entry: Any, message: str
) -> None:
    values = _mapping()
    values[collection] = entry
    with pytest.raises(ValueError, match=message):
        parse_final_run_config(values)


@pytest.mark.parametrize(
    "collection, field, replacement, message",
    [
        ("repetitions", "seed", True, "nonnegative integer"),
        ("repetitions", "repetition", -1, "nonnegative integer"),
        ("budgets", "evaluations", 0, "positive integer"),
        ("budgets", "evaluations", True, "positive integer"),
    ],
)
def test_repetition_and_budget_numbers_are_strict(
    collection: str, field: str, replacement: Any, message: str
) -> None:
    values = _mapping()
    values[collection][0][field] = replacement
    with pytest.raises(ValueError, match=message):
        parse_final_run_config(values)


def test_moead_evaluator_requires_cross_probability_one() -> None:
    values = _mapping()
    values["evaluators"][1]["crossover_probability"] = 0.5
    with pytest.raises(ValueError, match="MOEA/D"):
        parse_final_run_config(values)


def test_final_candidates_reject_non_best_representatives() -> None:
    values = _mapping()
    values["candidates"][0]["representative"] = "Middle"
    with pytest.raises(ValueError, match="representative must be Best"):
        parse_final_run_config(values)


def test_json_objects_reject_non_json_values() -> None:
    values = _mapping()
    values["provenance"]["unsupported"] = object()
    with pytest.raises(ValueError, match="finite JSON values"):
        parse_final_run_config(values)
