"""Validation and immutable array preparation for final observations."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from itertools import pairwise
from operator import attrgetter
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from mohh.arrays import immutable_copy

if TYPE_CHECKING:
    from mohh.evaluation.final_observation import FinalObservation


def validate_final_budget_evidence(observations: Iterable[FinalObservation]) -> None:
    """Bind budget labels, evaluator schedules, and per-run counts in a batch."""
    requested_by_budget: dict[str, int | None] = {}
    generation_by_schedule: dict[tuple[str, str, str], int] = {}
    runs: dict[str, list[FinalObservation]] = defaultdict(list)
    for item in observations:
        runs[item.run_id].append(item)
        requested, generation = item.requested_evaluations, item.checkpoint_generation
        if requested_by_budget.setdefault(item.budget_id, requested) != requested:
            raise ValueError(
                f"budget {item.budget_id!r} has conflicting requested evaluations"
            )
        if generation is None:
            continue
        schedule = (
            item.budget_id,
            item.evaluator_moea_id,
            item.evaluation_configuration_id,
        )
        if generation_by_schedule.setdefault(schedule, generation) != generation:
            raise ValueError(
                f"budget {item.budget_id!r} has conflicting checkpoint generations "
                f"for evaluator and configuration {schedule[1:]}"
            )

    for run in runs.values():
        _validate_run_evidence(run)


_run_identity = attrgetter(
    "dataset_split",
    "candidate_id",
    "method",
    "instance_id",
    "instance_sha256",
    "repetition",
    "evaluator_moea_id",
    "evaluation_configuration_id",
    "requested_generations",
    "sampling_configuration_id",
    "sampling_seed",
    "initial_population_group_id",
)


def _validate_run_evidence(run: list[FinalObservation]) -> None:
    first = run[0]
    label = f"run {first.run_id!r}"
    budgets = {item.budget_id for item in run}
    if len(budgets) != len(run):
        raise ValueError(f"{label} has multiple observations for the same budget")
    for item in run[1:]:
        if item.seed != first.seed:
            raise ValueError(f"{label} has conflicting seeds across budgets")
        if _run_identity(item) != _run_identity(first):
            raise ValueError(
                f"{label} has conflicting execution settings across budgets"
            )
        if not (
            _same_matrix(item.initial_population, first.initial_population)
            and _same_matrix(item.initial_objectives, first.initial_objectives)
        ):
            raise ValueError(
                f"{label} has conflicting initial cohort content across budgets"
            )
    _validate_checkpoint_progress(run, label)


def _same_matrix(left: NDArray[Any] | None, right: NDArray[Any] | None) -> bool:
    if left is None or right is None:
        return left is right
    return (
        left.dtype == right.dtype
        and left.shape == right.shape
        and (left.tobytes() == right.tobytes())
    )


def _validate_checkpoint_progress(run: list[FinalObservation], label: str) -> None:
    captures = sorted(
        (
            item.requested_evaluations,
            item.checkpoint_generation,
            item.objective_evaluations,
        )
        for item in run
        if item.requested_evaluations is not None
        and item.checkpoint_generation is not None
    )
    for previous, current in pairwise(captures):
        _, generation, actual = current
        _, previous_generation, previous_actual = previous
        if generation < previous_generation or actual < previous_actual:
            raise ValueError(
                f"{label} has nonmonotonic checkpoint generations or actual evaluations"
            )
        if generation == previous_generation and actual != previous_actual:
            raise ValueError(
                f"{label} has conflicting actual evaluations at generation {generation}"
            )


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
    if generation is not None:
        _validate_capture_counters(item, generation)


def _validate_capture_counters(item: FinalObservation, generation: int) -> None:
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
