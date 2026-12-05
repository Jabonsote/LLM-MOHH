"""Immutable inputs and outputs for final evaluation."""

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

import numpy as np
from numpy.typing import NDArray

FRAME_METHODS: Mapping[str, frozenset[str]] = MappingProxyType(
    {
        "ge_vs_classics": frozenset({"ge", "cx", "pmx"}),
        "llamea_vs_classics": frozenset({"llamea", "cx", "pmx"}),
        "llamea_vs_ge": frozenset({"llamea", "ge"}),
        "all": frozenset({"ge", "llamea", "cx", "pmx"}),
    }
)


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

    def __post_init__(self) -> None:
        _validate_observation_header(self)
        points = np.array(self.front, dtype=np.float64, copy=True)
        if points.ndim != 2 or points.shape[0] == 0 or not np.isfinite(points).all():
            raise ValueError("front must be a nonempty finite matrix")
        points.setflags(write=False)
        object.__setattr__(self, "front", points)


@dataclass(frozen=True)
class FinalScore:
    """Per-observation score under one frame-specific normalization."""

    candidate_id: str
    instance_id: str
    repetition: int
    hypervolume: float


@dataclass(frozen=True)
class FinalMedianFront:
    """Observed run selected as the median under a frame-specific scale."""

    candidate_id: str
    instance_id: str
    repetition: int
    hypervolume: float
    raw_front: NDArray[np.float64]
    normalized_front: NDArray[np.float64]

    def __post_init__(self) -> None:
        for name in ("raw_front", "normalized_front"):
            points = np.array(getattr(self, name), dtype=np.float64, copy=True)
            points.setflags(write=False)
            object.__setattr__(self, name, points)


@dataclass(frozen=True)
class FinalFrameResult:
    """Persistable scientific snapshot for one isolated comparison frame."""

    frame_id: str
    snapshot_id: str
    dataset_split: str
    moea_id: str
    budget_id: str
    candidate_ids: tuple[str, ...]
    instance_bounds: Mapping[str, tuple[tuple[float, ...], tuple[float, ...]]]
    consolidated_fronts: Mapping[str, NDArray[np.float64]]
    normalized_consolidated_fronts: Mapping[str, NDArray[np.float64]]
    observations: tuple[FinalObservation, ...]
    scores: tuple[FinalScore, ...]
    median_fronts: tuple[FinalMedianFront, ...]
    protocol_version: str = "final-hv-v1"


def _validate_observation_header(item: FinalObservation) -> None:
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
    for field in (
        item.requested_generations,
        item.objective_evaluations,
        item.completed_generations,
        item.population_size,
    ):
        if type(field) is not int or field < 0:
            raise ValueError("MOEA counters must be non-negative integers")
    if item.objective_evaluations < 1 or item.population_size < 1:
        raise ValueError("completed MOEA runs require evaluations and a population")
    if item.requested_generations < 1 or (
        item.completed_generations > item.requested_generations
    ):
        raise ValueError("MOEA generation counters are inconsistent")
