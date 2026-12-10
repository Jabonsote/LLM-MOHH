"""Regression tests for final frame coverage and candidate identity."""

from dataclasses import asdict, replace
from hashlib import sha256
from itertools import product

import numpy as np
import pytest

from mohh.evaluation.final import FinalObservation, evaluate_final_frame

FRAME = "llamea_vs_ge"


@pytest.fixture
def observations() -> tuple[FinalObservation, ...]:
    return tuple(
        FinalObservation(
            candidate_id=method,
            method=method,
            instance_id=instance,
            instance_sha256=sha256(instance.encode()).hexdigest(),
            dataset_split="synthetic",
            repetition=repetition,
            run_id=f"{method}-{instance}-{evaluator}-{repetition}",
            seed=42 + repetition,
            evaluator_moea_id=evaluator,
            budget_id="small",
            requested_generations=1,
            objective_evaluations=4,
            completed_generations=1,
            population_size=4,
            front=np.array([[1, 3], [2, 2], [3, 1]]),
            evaluation_configuration_id="null-mutation",
            generator_moea_id="moead",
            generator_model_id="local-model" if method == "llamea" else None,
            operator_artifact_id=f"operator-{method}",
            representative="Best" if method == "ge" else None,
            mutation_id="null",
        )
        for method, instance, evaluator, repetition in product(
            ("ge", "llamea"), ("instance-a", "instance-b"), ("moead", "nsga2"), (0, 2)
        )
    )


def test_rejects_missing_evaluator_for_one_instance(observations):
    incomplete = tuple(
        item
        for item in observations
        if (item.instance_id, item.evaluator_moea_id) != ("instance-b", "nsga2")
    )

    with pytest.raises(ValueError, match="incomplete or unpaired.*instance-b"):
        evaluate_final_frame(incomplete, FRAME)


def test_rejects_missing_evaluator_for_one_candidate(observations):
    incomplete = tuple(
        item
        for item in observations
        if (item.candidate_id, item.evaluator_moea_id) != ("ge", "nsga2")
    )

    with pytest.raises(ValueError, match="incomplete or unpaired"):
        evaluate_final_frame(incomplete, FRAME)


def test_rejects_repetition_missing_for_an_entire_instance(observations):
    incomplete = tuple(
        item
        for item in observations
        if (item.instance_id, item.repetition) != ("instance-b", 2)
    )

    with pytest.raises(ValueError, match="incomplete or unpaired.*instance-b"):
        evaluate_final_frame(incomplete, FRAME)


def test_accepts_explicit_candidate_specific_settings(observations):
    configured = tuple(
        replace(item, evaluation_configuration_id="swap-mutation", mutation_id="swap")
        if item.candidate_id == "ge"
        else item
        for item in observations
    )

    result = evaluate_final_frame(configured, FRAME)

    assert len(result.scores) == len(configured)
    assert {score.evaluation_configuration_id for score in result.scores} == {
        "null-mutation",
        "swap-mutation",
    }


@pytest.mark.parametrize(
    ("missing_dimension", "missing_value"),
    [("instance_id", "instance-b"), ("repetition", 2)],
)
def test_rejects_incomplete_candidate_specific_configuration(
    observations, missing_dimension, missing_value
):
    additional = tuple(
        replace(item, run_id=f"{item.run_id}-swap", evaluation_configuration_id="swap")
        for item in observations
        if item.candidate_id == "ge"
        and getattr(item, missing_dimension) != missing_value
    )

    with pytest.raises(ValueError, match="incomplete or unpaired"):
        evaluate_final_frame((*observations, *additional), FRAME)


def test_rejects_different_settings_with_same_explicit_configuration(observations):
    conflicting = tuple(
        replace(item, mutation_id="swap") if item.candidate_id == "ge" else item
        for item in observations
    )

    with pytest.raises(ValueError, match="configuration identity.*different settings"):
        evaluate_final_frame(conflicting, FRAME)


def test_candidate_specific_coverage_cannot_be_inferred_from_default(observations):
    configured = tuple(
        replace(item, evaluation_configuration_id="default")
        if item.candidate_id == "ge"
        else item
        for item in observations
    )

    with pytest.raises(ValueError, match="requires explicit candidate configurations"):
        evaluate_final_frame(configured, FRAME)


@pytest.mark.parametrize(
    ("field", "value", "configuration"),
    [
        ("operator_artifact_id", "another-operator", "null-mutation"),
        ("operator_artifact_id", "another-operator", "nsga2-null-mutation"),
        ("representative", None, "nsga2-null-mutation"),
        ("generator_moea_id", "sms-emoa", "nsga2-null-mutation"),
        ("generator_model_id", "another-model", "nsga2-null-mutation"),
    ],
)
def test_candidate_identity_cannot_change_with_evaluator(
    observations, field, value, configuration
):
    configured = tuple(
        replace(item, evaluation_configuration_id=configuration)
        if item.evaluator_moea_id == "nsga2"
        else item
        for item in observations
    )
    conflicting = tuple(
        replace(item, **{field: value})
        if item.candidate_id == "ge" and item.evaluator_moea_id == "nsga2"
        else item
        for item in configured
    )

    with pytest.raises(ValueError, match="candidate identity.*generator or operator"):
        evaluate_final_frame(conflicting, FRAME)


def test_final_observation_rejects_non_best_representative(
    observations,
):
    values = asdict(observations[0])
    values["representative"] = "Middle"

    with pytest.raises(ValueError, match="representative must be Best"):
        FinalObservation(**values)
