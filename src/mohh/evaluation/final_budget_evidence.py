"""Cross-observation validation for final-evaluation budget captures."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from itertools import pairwise
from operator import attrgetter
from typing import Any


def validate_final_budget_evidence(observations: Iterable[Any]) -> None:
    """Bind budget labels, evaluator schedules, and per-run counts in a batch."""
    requested_by_budget: dict[str, int | None] = {}
    generation_by_schedule: dict[tuple[str, str, str, str], int] = {}
    population_by_schedule: dict[tuple[str, str, str, str], int] = {}
    runs: dict[str, list[Any]] = defaultdict(list)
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
            item.instance_id,
        )
        if generation_by_schedule.setdefault(schedule, generation) != generation:
            raise ValueError(
                f"budget {item.budget_id!r} has conflicting checkpoint generations "
                "for evaluator, configuration, and instance "
                f"{schedule[1:]}"
            )
        if (
            population_by_schedule.setdefault(schedule, item.population_size)
            != item.population_size
        ):
            raise ValueError(
                f"budget {item.budget_id!r} has conflicting population sizes "
                f"for evaluator, configuration, and instance {schedule[1:]}"
            )

    for run in runs.values():
        _validate_run_evidence(run)


__all__ = ["validate_final_budget_evidence"]


_run_identity = attrgetter(
    "dataset_split",
    "candidate_id",
    "method",
    "operator_artifact_id",
    "representative",
    "generator_model_id",
    "generator_moea_id",
    "instance_id",
    "instance_sha256",
    "repetition",
    "evaluator_moea_id",
    "evaluation_configuration_id",
    "mutation_id",
    "crossover_probability",
    "mutation_probability",
    "requested_generations",
    "sampling_configuration_id",
    "sampling_seed",
    "paired_initial_population",
    "initial_population_group_id",
)


def _validate_run_evidence(run: list[Any]) -> None:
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


def _same_matrix(left: Any, right: Any) -> bool:
    if left is None or right is None:
        return left is right
    return (
        bool(left.dtype == right.dtype)
        and left.shape == right.shape
        and left.tobytes() == right.tobytes()
    )


def _validate_checkpoint_progress(run: list[Any], label: str) -> None:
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
