"""Immutable inputs and outputs for final evaluation."""

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Mapping

import numpy as np
from numpy.typing import NDArray

from mohh.core.arrays import immutable_copy
from mohh.evaluation.final_observation import FinalObservation

FINAL_PROTOCOL_VERSION = "final-hv-riesz-v4"
FINAL_INDICATORS = ("HV", "Riesz")
PRIMARY_FINAL_INDICATOR = "HV"

#: Methods every declared final plan must include. ``ox`` is an additional
#: classical crossover that plans may declare; it is not required, so older
#: plans without it remain valid.
REQUIRED_FINAL_METHODS = frozenset({"ge", "llamea", "cx", "pmx"})


@dataclass(frozen=True)
class FinalFrameSpec:
    """Immutable final-comparison frame declaration."""

    frame_id: str
    methods: tuple[str, ...]
    mutation_id: str = "none"
    mutation_probability: float = 0.0
    crossover_probability: float = 1.0


FINAL_FRAME_SPECS: Mapping[str, FinalFrameSpec] = MappingProxyType(
    {
        "ge_vs_classics": FinalFrameSpec(
            "ge_vs_classics", ("ge", "cx", "pmx", "ox", "pbx", "uobx")
        ),
        "llamea_vs_classics": FinalFrameSpec(
            "llamea_vs_classics", ("llamea", "cx", "pmx", "ox", "pbx", "uobx")
        ),
        "llamea_vs_ge": FinalFrameSpec("llamea_vs_ge", ("llamea", "ge")),
        "all": FinalFrameSpec(
            "all", ("ge", "llamea", "cx", "pmx", "ox", "pbx", "uobx")
        ),
    }
)
FRAME_METHODS: Mapping[str, frozenset[str]] = MappingProxyType(
    {frame_id: frozenset(spec.methods) for frame_id, spec in FINAL_FRAME_SPECS.items()}
)
__all__ = [
    "FINAL_FRAME_SPECS",
    "FRAME_METHODS",
    "FINAL_PROTOCOL_VERSION",
    "FINAL_INDICATORS",
    "PRIMARY_FINAL_INDICATOR",
    "REQUIRED_FINAL_METHODS",
    "FinalFrameResult",
    "FinalFrameSpec",
    "FinalMedianFront",
    "FinalObservation",
    "FinalScore",
]


@dataclass(frozen=True)
class FinalScore:
    """Per-observation score under one frame-specific normalization."""

    candidate_id: str
    evaluator_moea_id: str
    evaluation_configuration_id: str
    instance_id: str
    repetition: int
    hypervolume: float
    riesz_energy: float = 0.0
    indicator_values: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        values = {
            "HV": self.hypervolume,
            "Riesz": self.riesz_energy,
            **self.indicator_values,
        }
        object.__setattr__(self, "indicator_values", MappingProxyType(values))


@dataclass(frozen=True)
class FinalMedianFront:
    """Observed run selected as the median under a frame-specific scale."""

    candidate_id: str
    evaluator_moea_id: str
    evaluation_configuration_id: str
    instance_id: str
    repetition: int
    hypervolume: float
    raw_front: NDArray[np.float64]
    normalized_front: NDArray[np.float64]
    riesz_energy: float = 0.0
    indicator: str = "HV"
    indicator_values: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("raw_front", "normalized_front"):
            points = immutable_copy(getattr(self, name), dtype=np.float64)
            object.__setattr__(self, name, points)
        values = {
            "HV": self.hypervolume,
            "Riesz": self.riesz_energy,
            **self.indicator_values,
        }
        object.__setattr__(self, "indicator_values", MappingProxyType(values))


@dataclass(frozen=True)
class FinalFrameResult:
    """Persistable scientific snapshot for one isolated comparison frame."""

    frame_id: str
    snapshot_id: str
    dataset_split: str
    evaluator_moea_ids: tuple[str, ...]
    budget_id: str
    candidate_ids: tuple[str, ...]
    instance_bounds: Mapping[str, tuple[tuple[float, ...], tuple[float, ...]]]
    consolidated_fronts: Mapping[str, NDArray[np.float64]]
    normalized_consolidated_fronts: Mapping[str, NDArray[np.float64]]
    observations: tuple[FinalObservation, ...]
    scores: tuple[FinalScore, ...]
    median_fronts: tuple[FinalMedianFront, ...]
    protocol_version: str = FINAL_PROTOCOL_VERSION
    instance_diagnostics: Mapping[str, str] = field(default_factory=dict)
    plan_id: str | None = None
    median_fronts_by_indicator: Mapping[str, tuple[FinalMedianFront, ...]] = field(
        default_factory=dict
    )

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "instance_bounds",
            MappingProxyType(dict(self.instance_bounds)),
        )
        object.__setattr__(
            self,
            "instance_diagnostics",
            MappingProxyType(dict(self.instance_diagnostics)),
        )
        medians = self.median_fronts_by_indicator or {
            PRIMARY_FINAL_INDICATOR: self.median_fronts
        }
        object.__setattr__(
            self,
            "median_fronts_by_indicator",
            MappingProxyType(
                {key: tuple(value) for key, value in medians.items()}
            ),
        )
        for name in ("consolidated_fronts", "normalized_consolidated_fronts"):
            values = getattr(self, name)
            frozen = {
                key: immutable_copy(front, dtype=np.float64)
                for key, front in values.items()
            }
            object.__setattr__(self, name, MappingProxyType(frozen))
