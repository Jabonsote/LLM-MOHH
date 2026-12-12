"""Hypervolume of Pareto fronts with the reference-point modes of the benchmark app.

HV parameters from https://github.com/CibrianA04/moeas-BenchMarkApp
"""

from __future__ import annotations

import sys

import numpy as np
from numpy.typing import NDArray

# HV reference point modes (from moeas-BenchMarkApp)
HV_MODOS = ("nadir", "nadir_x1.1", "fijo")


def _estimate_ideal_nadir(
    points: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Estimate ideal and nadir from a set of points (minimization)."""
    P = np.asarray(points, dtype=np.float64)
    return (
        np.ascontiguousarray(P.min(axis=0)),
        np.ascontiguousarray(P.max(axis=0)),
    )


def _fixed_reference(
    n_obj: int, hv_punto_fijo: NDArray[np.float64] | None
) -> NDArray[np.float64]:
    """Validate and return the explicit ``fijo`` reference point."""
    if hv_punto_fijo is None:
        raise ValueError("hv_modo='fijo' requires hv_punto_fijo vector.")
    pf = np.asarray(hv_punto_fijo, dtype=np.float64).ravel()
    if pf.shape != (n_obj,):
        raise ValueError(f"hv_punto_fijo must have length {n_obj}; got {pf.shape}.")
    return pf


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
        return _fixed_reference(P.shape[1], hv_punto_fijo)

    ideal, nadir = _estimate_ideal_nadir(P)
    if hv_modo == "nadir_x1.1":
        # 10% margin of the range per objective
        return np.ascontiguousarray(nadir + 0.1 * (nadir - ideal))
    return nadir


def _warn_nondominating_reference(
    reference: NDArray[np.float64], points: NDArray[np.float64]
) -> None:
    """Report an HV reference that does not weakly dominate every point.

    Minimization: a reference must be >= the front's nadir in every
    objective. Points outside the reference box contribute no volume, so the
    value would silently shrink instead of reflecting the fixed point asked
    for.
    """
    nadir = points.max(axis=0)
    if np.all(np.asarray(reference) >= nadir):
        return
    print(
        f"warning: HV reference {np.asarray(reference).tolist()} does not "
        f"dominate the front (nadir {nadir.tolist()}); points outside it "
        "contribute no hypervolume",
        file=sys.stderr,
    )


def _hv_reference(
    points: NDArray[np.float64],
    reference: NDArray[np.float64] | None,
    hv_modo: str,
    hv_punto_fijo: NDArray[np.float64] | None,
) -> NDArray[np.float64]:
    """Return the reference HV uses, warning instead of clamping a fixed one."""
    fixed = reference is not None or hv_modo == "fijo"
    if reference is None:
        ref = compute_hv_reference(points, hv_modo, hv_punto_fijo)
    else:
        ref = np.asarray(reference, dtype=np.float64)
    if fixed:
        _warn_nondominating_reference(ref, points)
        return ref
    # Nadir modes already dominate the front by construction; keep the
    # historical guard for them untouched.
    guarded: NDArray[np.float64] = np.maximum(ref, points.max(axis=0))
    return guarded


def compute_hv(
    points: NDArray[np.float64],
    reference: NDArray[np.float64] | None = None,
    hv_modo: str = "nadir_x1.1",
    hv_punto_fijo: NDArray[np.float64] | None = None,
) -> float:
    """Hypervolume (minimization) via pymoo.

    If *reference* is None, computes it based on *hv_modo*. An explicit
    reference (the ``reference`` argument or ``hv_modo='fijo'``) is honored
    exactly: if it does not weakly dominate the front a warning is printed on
    stderr instead of silently clamping it to the nadir. The nadir modes keep
    their historical guard.
    """
    from pymoo.indicators.hv import HV  # type: ignore[import-untyped]

    P = np.asarray(points, dtype=np.float64)
    if P.shape[0] == 0:
        return 0.0
    return float(HV(ref_point=_hv_reference(P, reference, hv_modo, hv_punto_fijo))(P))
