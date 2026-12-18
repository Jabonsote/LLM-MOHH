"""Evaluate one .pof front: hypervolume plus the final Riesz potential.

The final Riesz indicator is the reference ``potential_energy`` of a front
(``s = m + 1``, ``log(1 + U)``) applied to consolidated unit-box
coordinates; ``potential_energy`` itself does not normalize. The generic
pairwise s-energy remains available for explicit Riesz arguments. It is
distinct from pymoo's Riesz-energy reference-direction
factory used by MOEA/D, NSGA-III and RVEA.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from mohh.analysis.pof.hypervolume import compute_hv, compute_hv_reference
from mohh.analysis.pof.indicator_results import (
    IndicatorResult,
    generic_energy_result,
    potential_result,
    uses_generic_energy,
)
from mohh.analysis.pof.io import PofFile
from mohh.analysis.pof.scenario_reference import scenario_references
from mohh.analysis.pof.scenarios import _filter_nondominated, scenario_key


def _hv_reference(
    points: NDArray[np.float64],
    hv_reference: NDArray[np.float64] | None,
    hv_modo: str,
    hv_punto_fijo: NDArray[np.float64] | None,
) -> NDArray[np.float64]:
    """Explicit HV reference when given, else the one of *hv_modo*."""
    if hv_reference is not None:
        return np.asarray(hv_reference, dtype=np.float64)
    return compute_hv_reference(points, hv_modo, hv_punto_fijo)


def evaluate_front(
    pof: PofFile,
    hv_modo: str = "nadir_x1.1",
    hv_punto_fijo: NDArray[np.float64] | None = None,
    hv_reference: NDArray[np.float64] | None = None,
    riesz_s: float | None = None,
    riesz_distance: str = "euclidean",
    riesz_normalize: bool | None = None,
    riesz_p_minkowski: float | None = None,
    filter_nondominated: bool = True,
    riesz_bounds: tuple[tuple[float, ...], tuple[float, ...]] | None = None,
) -> IndicatorResult:
    """Compute HV and the final Riesz potential for one ``.pof`` file.

    ``riesz_bounds`` supplies consolidated limits for the potential (the
    front's own ideal/nadir otherwise); explicit Riesz arguments select the
    generic s-energy instead. The result records the definition used in
    ``riesz_definition`` and the bounds applied in ``riesz_bounds``.
    """
    points = pof.points
    if filter_nondominated:
        points = _filter_nondominated(points)
    # HV stays scenario/reference based and is unaffected by this choice.
    hv_ref = _hv_reference(points, hv_reference, hv_modo, hv_punto_fijo)
    hv = compute_hv(points, reference=hv_ref)
    if uses_generic_energy(riesz_s, riesz_distance, riesz_normalize, riesz_p_minkowski):
        return generic_energy_result(
            points,
            hv,
            hv_ref,
            riesz_s,
            riesz_distance,
            riesz_normalize,
            riesz_p_minkowski,
        )
    return potential_result(points, hv, hv_ref, riesz_bounds)


def evaluate_fronts(
    pofs: list[PofFile],
    hv_modo: str = "nadir_x1.1",
    hv_punto_fijo: NDArray[np.float64] | None = None,
    filter_nondominated: bool = True,
    **front_options: Any,
) -> list[IndicatorResult]:
    """Evaluate every POF with ONE HV reference per metadata scenario.

    Extra keyword arguments are forwarded to :func:`evaluate_front`. A POF
    without metadata, or a scenario with a single POF, keeps exactly the
    per-file reference of :func:`evaluate_front`.
    """
    references = scenario_references(pofs, hv_modo, hv_punto_fijo, filter_nondominated)
    return [
        evaluate_front(
            pof,
            hv_modo=hv_modo,
            hv_punto_fijo=hv_punto_fijo,
            hv_reference=references[key] if (key := scenario_key(pof)) else None,
            filter_nondominated=filter_nondominated,
            **front_options,
        )
        for pof in pofs
    ]


__all__ = ["IndicatorResult", "evaluate_front", "evaluate_fronts"]
