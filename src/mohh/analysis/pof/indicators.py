"""Quality indicators for Pareto fronts: Hypervolume and final Riesz energy.

HV parameters from https://github.com/CibrianA04/moeas-BenchMarkApp
The final Riesz indicator is the reference ``potential_energy`` of a ``.pof``
front (``s = m + 1``, no normalization, ``log(1 + U)``), provided by
:mod:`mohh.indicators.riesz`. It is distinct from pymoo's Riesz-energy
reference-direction factory used by MOEA/D, NSGA-III and RVEA.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.spatial.distance import cdist  # type: ignore[import-untyped]

from mohh.analysis.pof.io import PofFile
from mohh.indicators.riesz import potential_energy

# HV reference point modes (from moeas-BenchMarkApp)
HV_MODOS = ("nadir", "nadir_x1.1", "fijo")

# Distance metrics for Riesz Energy (from RSESubsetSelection)
RIESZ_DISTANCES = (
    "euclidean",
    "cityblock",
    "chebyshev",
    "cosine",
    "correlation",
    "canberra",
    "braycurtis",
    "mahalanobis",
    "minkowski",
)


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


def _filter_nondominated(points: NDArray[np.float64]) -> NDArray[np.float64]:
    """Keep only non-dominated points (minimization)."""
    P = np.asarray(points, dtype=np.float64)
    n = P.shape[0]
    if n <= 1:
        return P.copy()
    keep = np.ones(n, dtype=bool)
    for i in range(n):
        dominates_i = np.all(P <= P[i], axis=1) & np.any(P < P[i], axis=1)
        dominates_i[i] = False
        if dominates_i.any():
            keep[i] = False
    return np.ascontiguousarray(P[keep])


def _estimate_ideal_nadir(
    points: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Estimate ideal and nadir from a set of points (minimization)."""
    P = np.asarray(points, dtype=np.float64)
    return (
        np.ascontiguousarray(P.min(axis=0)),
        np.ascontiguousarray(P.max(axis=0)),
    )


def compute_hv_reference(
    points: NDArray[np.float64],
    hv_modo: str = "nadir_x1.1",
    hv_punto_fijo: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    """Compute HV reference point based on mode.

    Modes (from moeas-BenchMarkApp):
    - "nadir": nadir (max per objective)
    - "nadir_x1.1": nadir + 0.1*(nadir - ideal) [DEFAULT]
    - "fijo": use hv_punto_fijo vector
    """
    if hv_modo not in HV_MODOS:
        raise ValueError(f"Invalid hv_modo: '{hv_modo}'. Use one of {HV_MODOS}.")

    P = np.asarray(points, dtype=np.float64)
    if P.shape[0] == 0:
        raise ValueError("Cannot compute reference from empty set.")

    if hv_modo == "fijo":
        if hv_punto_fijo is None:
            raise ValueError("hv_modo='fijo' requires hv_punto_fijo vector.")
        pf = np.asarray(hv_punto_fijo, dtype=np.float64).ravel()
        if pf.shape != (P.shape[1],):
            raise ValueError(
                f"hv_punto_fijo must have length {P.shape[1]}; got {pf.shape}."
            )
        return pf

    ideal, nadir = _estimate_ideal_nadir(P)
    if hv_modo == "nadir_x1.1":
        # 10% margin of the range per objective
        return np.ascontiguousarray(nadir + 0.1 * (nadir - ideal))
    return nadir


def compute_hv(
    points: NDArray[np.float64],
    reference: NDArray[np.float64] | None = None,
    hv_modo: str = "nadir_x1.1",
    hv_punto_fijo: NDArray[np.float64] | None = None,
) -> float:
    """Hypervolume (minimization) via pymoo.

    If *reference* is None, computes it based on *hv_modo*.
    """
    from pymoo.indicators.hv import HV  # type: ignore[import-untyped]

    P = np.asarray(points, dtype=np.float64)
    if P.shape[0] == 0:
        return 0.0

    if reference is None:
        ref = compute_hv_reference(P, hv_modo, hv_punto_fijo)
    else:
        ref = np.asarray(reference, dtype=np.float64)

    # Ensure ref dominates all points (minimization: ref >= point in every obj)
    ref = np.maximum(ref, P.max(axis=0))
    return float(HV(ref_point=ref)(P))


def compute_riesz_energy(
    points: NDArray[np.float64],
    s: float = 2.0,
    distance: str = "euclidean",
    normalize: bool = True,
    p_minkowski: float | None = None,
) -> float:
    """Riesz s-energy of a point set (lower = more uniform).

    E_s = sum_{i<j} 1 / ||x_i - x_j||^s

    Parameters from RSESubsetSelection:
    - s: exponent (default 2.0)
    - distance: metric name (default "euclidean")
    - normalize: scale to unit box first (default True)
    - p_minkowski: p value for minkowski distance (required if distance="minkowski")
    """
    if distance not in RIESZ_DISTANCES:
        raise ValueError(
            f"Invalid distance: '{distance}'. Use one of {RIESZ_DISTANCES}."
        )
    if distance == "minkowski" and p_minkowski is None:
        raise ValueError("distance='minkowski' requires p_minkowski parameter.")

    P = np.asarray(points, dtype=np.float64)
    n = P.shape[0]
    if n < 2:
        return 0.0

    if normalize:
        lo = P.min(axis=0)
        hi = P.max(axis=0)
        span = np.where(hi > lo, hi - lo, 1.0)
        P = (P - lo) / span

    # Compute pairwise distances
    if distance == "minkowski":
        dist = cdist(P, P, metric="minkowski", p=p_minkowski)
    elif distance == "mahalanobis":
        # Mahalanobis requires covariance; fall back to euclidean if singular
        try:
            VI = np.linalg.inv(np.cov(P.T))
            dist = cdist(P, P, metric="mahalanobis", VI=VI)
        except np.linalg.LinAlgError:
            dist = cdist(P, P, metric="euclidean")
    else:
        dist = cdist(P, P, metric=distance)

    # Zero diagonal -> ignore; guard against duplicate points
    np.fill_diagonal(dist, np.inf)
    dist[dist == 0] = np.finfo(np.float64).eps

    # Sum over i<j (upper triangle)
    iu = np.triu_indices(n, k=1)
    pair_energies = 1.0 / (dist[iu] ** s)
    return float(pair_energies.sum())


def normalize_by_bounds(
    points: NDArray[np.float64],
    bounds: tuple[NDArray[np.float64], NDArray[np.float64]],
) -> NDArray[np.float64]:
    """Scale points to the unit box of ``(ideal, nadir)`` (unit-box scaling).

    An objective whose bounds coincide (zero span) maps to ``0`` instead of
    dividing by zero, matching the zero-width guard of the final framework.
    """
    low, high = bounds
    span = np.where(high > low, high - low, 1.0)
    return np.ascontiguousarray((np.asarray(points, dtype=np.float64) - low) / span)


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

    By default the Riesz value is :func:`potential_energy` applied to the
    front **normalized by instance** (ideal/nadir of the consolidated front,
    exactly like HV on the ``_norm`` POF): ``s = m + 1``, ``log(1 + U)`` on
    unit-box coordinates. ``riesz_bounds`` supplies those consolidated
    limits; without them the front's own ideal/nadir are used. Passing an
    explicit ``riesz_s``, a non-euclidean distance, ``riesz_normalize`` or a
    Minkowski ``p`` selects the generic pairwise-energy definition of
    :func:`compute_riesz_energy`. The result records the definition used in
    ``riesz_definition`` and the bounds applied in ``riesz_bounds``.
    """
    points = pof.points
    if filter_nondominated:
        points = _filter_nondominated(points)

    # HV stays scenario/reference based and is unaffected by this choice.
    if hv_reference is not None:
        hv_ref = np.asarray(hv_reference, dtype=np.float64)
    else:
        hv_ref = compute_hv_reference(points, hv_modo, hv_punto_fijo)
    hv = compute_hv(points, reference=hv_ref)

    use_generic = (
        riesz_s is not None
        or riesz_distance != "euclidean"
        or riesz_normalize is not None
        or riesz_p_minkowski is not None
    )
    if use_generic:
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

    if riesz_bounds is not None:
        low = np.asarray(riesz_bounds[0], dtype=np.float64)
        high = np.asarray(riesz_bounds[1], dtype=np.float64)
    else:
        low, high = _estimate_ideal_nadir(points)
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
