"""Validation and immutable array preparation for final observations."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from mohh.arrays import immutable_copy
from mohh.evaluation.final_budget_evidence import validate_final_budget_evidence

__all__ = [
    "prepare_observation_arrays",
    "validate_final_budget_evidence",
    "validate_observation_header",
]


def prepare_observation_arrays(
    item: Any,
) -> tuple[NDArray[np.float64], NDArray[Any] | None, NDArray[np.float64] | None]:
    front = _readonly_matrix(item.front, "front")
    if front is None:
        raise ValueError("front must be provided")
    if item.dataset_split == "test" and item.initial_population is None:
        raise ValueError("test evaluations require the evaluated initial population")
    if item.dataset_split == "test":
        _validate_test_configuration_identity(item)
    population = _readonly_decisions(item.initial_population)
    objectives = _readonly_matrix(item.initial_objectives, "initial_objectives")
    _validate_initial_cohort(
        population, objectives, front.shape[1], item.population_size
    )
    _validate_elapsed_time(
        item.moea_elapsed_ns, item.adapter_setup_ns, item.pymoo_run_ns
    )
    return front, population, objectives


def validate_observation_header(item: Any) -> None:
    _validate_identity(item)
    _validate_run_parameters(item)
    _validate_checkpoint_metadata(item)


def _validate_checkpoint_metadata(item: Any) -> None:
    requested = item.requested_evaluations
    generation = item.checkpoint_generation
    if (requested is None) != (generation is None):
        raise ValueError("checkpoint budget and generation must be provided together")
    if requested is not None and (
        type(requested) is not int
        or requested < 1
        or type(generation) is not int
        or generation < 1
    ):
        raise ValueError("checkpoint budget and generation must be positive integers")
    if requested is not None and generation is not None:
        expected_generation = max(1, requested // item.population_size)
        if generation != expected_generation:
            raise ValueError(
                f"checkpoint generation {generation} does not match expected "
                f"generation {expected_generation} for budget {item.budget_id!r} "
                f"({requested} requested evaluations, "
                f"population {item.population_size})"
            )
        _validate_capture_counters(item, generation)


def _validate_capture_counters(item: Any, generation: int) -> None:
    # The recorder sees generation 1 just after evaluating the initial cohort.
    if item.completed_generations != generation - 1:
        raise ValueError("checkpoint generation counters are inconsistent")
    actual = item.objective_evaluations
    if actual < item.population_size:
        raise ValueError("checkpoint actual evaluations are below the population size")
    if generation == 1 and actual != item.population_size:
        raise ValueError(
            "initial checkpoint actual evaluations must match its population size"
        )


def _readonly_matrix(values: Any, name: str) -> NDArray[np.float64] | None:
    if values is None:
        return None
    matrix = np.array(values, dtype=np.float64, copy=True)
    if matrix.ndim != 2 or not matrix.shape[0] or not np.isfinite(matrix).all():
        raise ValueError(f"{name} must be a nonempty finite matrix")
    return immutable_copy(matrix)


def _readonly_decisions(values: Any) -> NDArray[Any] | None:
    if values is None:
        return None
    matrix = np.array(values, copy=True)
    if (
        matrix.ndim != 2
        or not matrix.shape[0]
        or not np.issubdtype(matrix.dtype, np.number)
        or not np.isfinite(matrix).all()
    ):
        raise ValueError("initial_population must be a nonempty finite numeric matrix")
    return immutable_copy(matrix)


def _validate_initial_cohort(
    initial: NDArray[Any] | None,
    objectives: NDArray[np.float64] | None,
    objective_count: int,
    population_size: int,
) -> None:
    if (initial is None) != (objectives is None):
        raise ValueError("initial solutions and objectives must be provided together")
    if initial is not None and (
        objectives is None
        or len(initial) != len(objectives)
        or len(initial) != population_size
        or objectives.shape[1] != objective_count
    ):
        raise ValueError("initial solutions and objectives have incompatible shapes")


def _validate_identity(item: Any) -> None:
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
    if item.method not in {"ge", "llamea", "cx", "pmx", "ox"}:
        raise ValueError("method must be ge, llamea, cx, pmx, or ox")
    if item.dataset_split not in {"test", "synthetic"}:
        raise ValueError("final evaluation accepts only test or synthetic data")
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


def _validate_test_configuration_identity(item: Any) -> None:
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
            and item.representative in {"Best", "Middle", "Worst"}
        )
    elif item.method == "llamea":
        method_provenance = (
            item.generator_moea_id is not None and item.generator_model_id is not None
        )
    if not complete or not method_provenance:
        raise ValueError("test evaluation requires complete operator provenance")


def _validate_run_parameters(item: Any) -> None:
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


def _validate_elapsed_time(*values: int | None) -> None:
    if any(
        value is not None and (type(value) is not int or value < 0) for value in values
    ):
        raise ValueError("MOEA timings must be non-negative integers")
