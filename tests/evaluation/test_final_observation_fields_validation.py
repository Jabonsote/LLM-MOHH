"""Direct identity and parameter validation regressions for final observations."""

from dataclasses import replace

import numpy as np
import pytest

from mohh.evaluation.final import FinalObservation


def _base() -> FinalObservation:
    return FinalObservation(
        candidate_id="cx",
        method="cx",
        instance_id="instance-1",
        instance_sha256="0" * 64,
        dataset_split="synthetic",
        repetition=0,
        run_id="run-1",
        seed=1,
        evaluator_moea_id="moead",
        budget_id="small",
        requested_generations=1,
        objective_evaluations=1,
        completed_generations=0,
        population_size=1,
        front=np.array([[1.0, 2.0]]),
    )


@pytest.mark.parametrize("paired", [True, False])
def test_paired_initial_population_accepts_boolean(paired):
    item = replace(_base(), paired_initial_population=paired)
    assert item.paired_initial_population is paired


def test_paired_initial_population_rejects_non_boolean():
    with pytest.raises(ValueError, match="paired_initial_population must be a boolean"):
        replace(_base(), paired_initial_population=1)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("candidate_id", "", "candidate, instance"),
        ("instance_id", "", "candidate, instance"),
        ("run_id", "", "candidate, instance"),
        ("evaluator_moea_id", "", "candidate, instance"),
        ("budget_id", "", "candidate, instance"),
        ("evaluation_configuration_id", "", "candidate, instance"),
        ("instance_sha256", "x" * 64, "lowercase SHA"),
        ("instance_sha256", "0" * 63, "lowercase SHA"),
        ("instance_sha256", "G" * 64, "lowercase SHA"),
        ("method", "bad", "method must be"),
        ("dataset_split", "bad", "only test or synthetic"),
        ("representative", "Middle", "representative must be Best"),
        ("generator_moea_id", "", "optional evaluation identities"),
        ("mutation_id", "", "optional evaluation identities"),
        ("crossover_probability", 2, "between zero and one"),
        ("mutation_probability", -1, "between zero and one"),
    ],
)
def test_identity_rejects_invalid_fields(field, value, message):
    with pytest.raises(ValueError, match=message):
        replace(_base(), **{field: value})


def test_test_llm_operator_needs_model_provenance_not_generator_moea():
    item = replace(
        _base(),
        candidate_id="gpt-oss-evaluation",
        method="llamea",
        dataset_split="test",
        evaluation_configuration_id="nsga2-null-mutation",
        generator_model_id="openai/gpt-oss-20b",
        operator_artifact_id="operator-artifact",
        mutation_id="none",
        crossover_probability=1.0,
        mutation_probability=0.0,
        paired_initial_population=True,
        initial_population=np.array([[0, 1]]),
        initial_objectives=np.array([[1.0, 2.0]]),
    )

    assert item.generator_moea_id is None


def test_test_llm_operator_still_requires_model_provenance():
    with pytest.raises(ValueError, match="complete operator provenance"):
        replace(
            _base(),
            candidate_id="gpt-oss-evaluation",
            method="llamea",
            dataset_split="test",
            evaluation_configuration_id="nsga2-null-mutation",
            operator_artifact_id="operator-artifact",
            mutation_id="none",
            crossover_probability=1.0,
            mutation_probability=0.0,
            paired_initial_population=True,
            initial_population=np.array([[0, 1]]),
            initial_objectives=np.array([[1.0, 2.0]]),
        )


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("repetition", -1, "repetition"),
        ("seed", -1, "seed"),
        ("sampling_seed", -1, "sampling seed"),
        ("requested_generations", 0, "generation counters"),
        ("completed_generations", 2, "generation counters"),
        ("objective_evaluations", 0, "evaluations"),
        ("population_size", 0, "population"),
    ],
)
def test_run_parameters_reject_invalid_counters(field, value, message):
    with pytest.raises(ValueError, match=message):
        replace(_base(), **{field: value})
