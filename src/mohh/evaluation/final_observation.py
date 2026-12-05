"""Validated raw result of one final-evaluation run."""

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from mohh.arrays import immutable_copy


@dataclass(frozen=True)
class FinalObservation:
    """One raw objective front and its complete evaluation identity."""

    candidate_id: str
    method: str
    instance_id: str
    instance_sha256: str
    dataset_split: str
    repetition: int
    run_id: str
    seed: int
    moea_id: str
    budget_id: str
    requested_generations: int
    objective_evaluations: int
    completed_generations: int
    population_size: int
    front: NDArray[np.float64]
    initial_population: NDArray[np.float64] | None = None
    initial_objectives: NDArray[np.float64] | None = None
    moea_elapsed_ns: int | None = None
    adapter_setup_ns: int | None = None
    pymoo_run_ns: int | None = None

    def __post_init__(self) -> None:
        _validate_header(self)
        points = _readonly_matrix(self.front, "front")
        if points is None:
            raise ValueError("front must be provided")
        if self.dataset_split == "test" and self.initial_population is None:
            raise ValueError(
                "test evaluations require the evaluated initial population"
            )
        initial = _readonly_matrix(self.initial_population, "initial_population")
        objectives = _readonly_matrix(self.initial_objectives, "initial_objectives")
        _validate_initial_cohort(initial, objectives, points.shape[1])
        _validate_elapsed_time(
            self.moea_elapsed_ns, self.adapter_setup_ns, self.pymoo_run_ns
        )
        object.__setattr__(self, "front", points)
        object.__setattr__(self, "initial_population", initial)
        object.__setattr__(self, "initial_objectives", objectives)


def _readonly_matrix(values: Any, name: str) -> NDArray[np.float64] | None:
    if values is None:
        return None
    matrix = np.array(values, dtype=np.float64, copy=True)
    if matrix.ndim != 2 or not matrix.shape[0] or not np.isfinite(matrix).all():
        raise ValueError(f"{name} must be a nonempty finite matrix")
    return immutable_copy(matrix)


def _validate_initial_cohort(
    initial: NDArray[np.float64] | None,
    objectives: NDArray[np.float64] | None,
    objective_count: int,
) -> None:
    if (initial is None) != (objectives is None):
        raise ValueError("initial solutions and objectives must be provided together")
    if initial is not None and (
        objectives is None
        or len(initial) != len(objectives)
        or objectives.shape[1] != objective_count
    ):
        raise ValueError("initial solutions and objectives have incompatible shapes")


def _validate_header(item: FinalObservation) -> None:
    _validate_identity(item)
    _validate_run_parameters(item)


def _validate_identity(item: FinalObservation) -> None:
    identities = (
        item.candidate_id,
        item.instance_id,
        item.run_id,
        item.moea_id,
        item.budget_id,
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


def _validate_run_parameters(item: FinalObservation) -> None:
    if type(item.repetition) is not int or item.repetition < 0:
        raise ValueError("repetition must be a non-negative integer")
    if type(item.seed) is not int or item.seed < 0:
        raise ValueError("seed must be a non-negative integer")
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
