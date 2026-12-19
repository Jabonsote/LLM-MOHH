"""Indicator result record and its Riesz potential/energy constructors."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from types import MappingProxyType
from typing import Mapping, cast

import numpy as np
from numpy.typing import NDArray

from mohh.analysis.pof.hypervolume import _estimate_ideal_nadir
from mohh.analysis.pof.riesz_indicators import (
    compute_riesz_energy,
    normalize_by_bounds,
)
from mohh.indicators.riesz import potential_energy


@dataclass(frozen=True)
class IndicatorResult:
    hv: float
    riesz_energy: float
    n_points: int
    n_obj: int
    hv_reference: NDArray[np.float64] | None = None
    riesz_distance: str = "euclidean"
    riesz_s: float = 2.0
    riesz_definition: str = "potential_energy_normalized"
    riesz_bounds: tuple[tuple[float, ...], tuple[float, ...]] | None = None
    indicator_values: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Expose named and future indicators through one immutable mapping."""
        values = {"HV": float(self.hv)}
        if self.riesz_definition != "not_computed_by_moea_benchmark":
            values["Riesz"] = float(self.riesz_energy)
        for name, value in self.indicator_values.items():
            if not isinstance(name, str) or not name.strip():
                raise ValueError("indicator names must be non-empty strings")
            numeric_value = float(value)
            if name in values and numeric_value != values[name]:
                raise ValueError(f"indicator_values conflicts with {name}")
            values[name] = numeric_value
        object.__setattr__(self, "indicator_values", MappingProxyType(values))

    def __getstate__(self) -> dict[str, object]:
        """Make the immutable indicator map pickle-compatible."""
        return {
            item.name: (
                dict(self.indicator_values)
                if item.name == "indicator_values"
                else getattr(self, item.name)
            )
            for item in fields(self)
        }

    def __setstate__(self, state: dict[str, object]) -> None:
        """Restore the immutable indicator map after unpickling."""
        for name, value in state.items():
            if name == "indicator_values":
                indicator_values = cast(Mapping[str, float], value)
                value = MappingProxyType(dict(indicator_values))
            object.__setattr__(self, name, value)


def uses_generic_energy(
    riesz_s: float | None,
    riesz_distance: str,
    riesz_normalize: bool | None,
    riesz_p_minkowski: float | None,
) -> bool:
    """True when any Riesz argument asks for the generic s-energy definition."""
    return (
        riesz_s is not None
        or riesz_distance != "euclidean"
        or riesz_normalize is not None
        or riesz_p_minkowski is not None
    )


def generic_energy_result(
    points: NDArray[np.float64],
    hv: float,
    hv_ref: NDArray[np.float64],
    riesz_s: float | None,
    riesz_distance: str,
    riesz_normalize: bool | None,
    riesz_p_minkowski: float | None,
) -> IndicatorResult:
    """Result of the explicit pairwise Riesz s-energy definition."""
    s = 2.0 if riesz_s is None else riesz_s
    normalize = True if riesz_normalize is None else riesz_normalize
    riesz = compute_riesz_energy(
        points,
        s=s,
        distance=riesz_distance,
        normalize=normalize,
        p_minkowski=riesz_p_minkowski,
    )
    return IndicatorResult(
        hv=hv,
        riesz_energy=riesz,
        n_points=int(points.shape[0]),
        n_obj=int(points.shape[1]),
        hv_reference=hv_ref,
        riesz_distance=riesz_distance,
        riesz_s=s,
        riesz_definition="generic_s_energy",
    )


def _potential_energy_bounds(
    points: NDArray[np.float64],
    riesz_bounds: tuple[tuple[float, ...], tuple[float, ...]] | None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Consolidated ideal/nadir for the potential, or the front's own."""
    if riesz_bounds is not None:
        return (
            np.asarray(riesz_bounds[0], dtype=np.float64),
            np.asarray(riesz_bounds[1], dtype=np.float64),
        )
    return _estimate_ideal_nadir(points)


def potential_result(
    points: NDArray[np.float64],
    hv: float,
    hv_ref: NDArray[np.float64],
    riesz_bounds: tuple[tuple[float, ...], tuple[float, ...]] | None,
) -> IndicatorResult:
    """Result of the final-protocol Riesz potential on unit-box coordinates."""
    low, high = _potential_energy_bounds(points, riesz_bounds)
    normalized = normalize_by_bounds(points, (low, high))
    return IndicatorResult(
        hv=hv,
        riesz_energy=potential_energy(normalized),
        n_points=int(points.shape[0]),
        n_obj=int(points.shape[1]),
        hv_reference=hv_ref,
        riesz_s=float(points.shape[1] + 1),
        riesz_definition="potential_energy_normalized",
        riesz_bounds=(tuple(low.tolist()), tuple(high.tolist())),
    )


__all__ = [
    "IndicatorResult",
    "generic_energy_result",
    "potential_result",
    "uses_generic_energy",
]
