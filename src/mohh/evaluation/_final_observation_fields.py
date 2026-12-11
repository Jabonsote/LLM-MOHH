"""Identity and parameter field validation for final observations."""

from typing import Any

METHODS = {"ge", "llamea", "cx", "pmx", "ox", "pbx", "uobx"}
DATASET_SPLITS = {"test", "synthetic"}
REPRESENTATIVES = {"Best"}


def validate_identity(item: Any) -> None:
    """Reject missing, malformed or inconsistent observation identities."""
    if (
        item.paired_initial_population is not None
        and type(item.paired_initial_population) is not bool
    ):
        raise ValueError("paired_initial_population must be a boolean when provided")
    identities = (
        item.candidate_id,
        item.instance_id,
        item.run_id,
        item.evaluator_moea_id,
        item.budget_id,
        item.evaluation_configuration_id,
    )
    if any(not isinstance(value, str) or not value.strip() for value in identities):
        raise ValueError(
            "candidate, instance, run, and context identities are required"
        )
    if not isinstance(item.instance_sha256, str) or (
        len(item.instance_sha256) != 64
        or any(char not in "0123456789abcdef" for char in item.instance_sha256)
    ):
        raise ValueError("instance identity must be a lowercase SHA-256 digest")
    if item.method not in METHODS:
        raise ValueError("method must be ge, llamea, cx, pmx, ox, pbx, or uobx")
    if item.dataset_split not in DATASET_SPLITS:
        raise ValueError("final evaluation accepts only test or synthetic data")
    if item.representative is not None and item.representative not in REPRESENTATIVES:
        raise ValueError("representative must be Best")
    if item.dataset_split == "test" and item.paired_initial_population is False:
        raise ValueError("test evaluation requires paired initial populations")
    optional_identities = (
        item.initial_population_group_id,
        item.sampling_configuration_id,
        item.generator_moea_id,
        item.generator_model_id,
        item.operator_artifact_id,
        item.representative,
        item.mutation_id,
    )
    if any(
        value is not None and (not isinstance(value, str) or not value.strip())
        for value in optional_identities
    ):
        raise ValueError("optional evaluation identities must be nonempty strings")
    probabilities = (item.crossover_probability, item.mutation_probability)
    if any(value is not None and not 0 <= value <= 1 for value in probabilities):
        raise ValueError("variation probabilities must be between zero and one")


def validate_test_configuration_identity(item: Any) -> None:
    """Require complete operator provenance for test-split observations."""
    complete = (
        item.evaluation_configuration_id != "default"
        and item.operator_artifact_id is not None
        and item.mutation_id is not None
        and item.crossover_probability is not None
        and item.mutation_probability is not None
    )
    method_provenance = True
    if item.method == "ge":
        method_provenance = (
            item.generator_moea_id is not None
            and item.representative in REPRESENTATIVES
        )
    elif item.method == "llamea":
        method_provenance = (
            item.generator_moea_id is not None and item.generator_model_id is not None
        )
    if not complete or not method_provenance:
        raise ValueError("test evaluation requires complete operator provenance")


def validate_run_parameters(item: Any) -> None:
    """Validate repetition, seeds, generations and evaluation counters."""
    if type(item.repetition) is not int or item.repetition < 0:
        raise ValueError("repetition must be a non-negative integer")
    if type(item.seed) is not int or item.seed < 0:
        raise ValueError("seed must be a non-negative integer")
    if item.sampling_seed is not None and (
        type(item.sampling_seed) is not int or item.sampling_seed < 0
    ):
        raise ValueError("sampling seed must be a non-negative integer")
    counters = (
        item.requested_generations,
        item.objective_evaluations,
        item.completed_generations,
        item.population_size,
    )
    if any(type(value) is not int or value < 0 for value in counters):
        raise ValueError("MOEA counters must be non-negative integers")
    if item.objective_evaluations < 1 or item.population_size < 1:
        raise ValueError("completed MOEA runs require evaluations and a population")
    if item.requested_generations < 1 or (
        item.completed_generations > item.requested_generations
    ):
        raise ValueError("MOEA generation counters are inconsistent")
