"""HV references and rescoping for the per-scenario reference protocol.

Mirrors ``_punto_hv`` of the reference app: HV values of different runs or
MOEAs are only comparable when they share the reference of their
``(MOP, m, source POF row count)`` scenario, computed over the UNION of every
point of the scenario.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import Any

import numpy as np
from numpy.typing import NDArray

from mohh.analysis.pof.hypervolume import compute_hv, compute_hv_reference
from mohh.analysis.pof.io import PofFile
from mohh.analysis.pof.reference_matching import (
    already_shared,
    require_same_length,
    shared_hv_reference,
)
from mohh.analysis.pof.scenarios import (
    ScenarioKey,
    _front_points,
    group_scenarios,
    union_points,
)


def scenario_references(
    pofs: Sequence[PofFile],
    hv_modo: str = "nadir_x1.1",
    hv_punto_fijo: NDArray[np.float64] | None = None,
    filter_nondominated: bool = True,
) -> dict[ScenarioKey, NDArray[np.float64]]:
    """One HV reference point per ``(MOP, m, source POF row count)`` scenario.

    The reference of a scenario is computed over the UNION of every point of
    every run/MOEA in it, so HV values are comparable inside the scenario.
    POFs without explicit metadata are not grouped (each keeps its own
    reference). A scenario with a single POF therefore gets exactly its
    per-file reference.
    """
    return {
        key: compute_hv_reference(
            union_points([pofs[index] for index in group], filter_nondominated),
            hv_modo,
            hv_punto_fijo,
        )
        for key, group in group_scenarios(pofs).items()
    }


def _rescope_group(
    indices: list[int],
    pofs: Sequence[PofFile],
    results: Sequence[Any],
    rescoped: list[Any],
) -> None:
    """Rescope one multi-file scenario group in place."""
    group_pofs = [pofs[index] for index in indices]
    group_results = [results[index] for index in indices]
    if already_shared(group_results):
        return
    shared = shared_hv_reference(group_pofs, group_results)
    if shared is None:
        return
    reference, filtered = shared
    for index, pof in zip(indices, group_pofs, strict=True):
        hv = compute_hv(_front_points(pof, filtered), reference=reference)
        rescoped[index] = replace(
            results[index],
            hv=hv,
            hv_reference=reference,
            indicator_values={**results[index].indicator_values, "HV": hv},
        )


def rescope_hv(pofs: Sequence[PofFile], results: Sequence[Any]) -> list[Any]:
    """Return *results* with ONE HV reference per metadata scenario.

    POFs are grouped by :func:`scenario_key` and every group with more than
    one file gets the shared reference of :func:`shared_hv_reference`, so HV
    of different runs/MOEAs becomes comparable before ranking. POFs without
    metadata, single-file groups, groups already sharing a reference (e.g. a
    fixed point) and groups whose mode cannot be recovered are returned
    unchanged; nothing but ``hv``/``hv_reference`` is touched.
    """
    require_same_length(pofs, results)
    rescoped = list(results)
    for indices in group_scenarios(pofs).values():
        if len(indices) >= 2:
            _rescope_group(indices, pofs, results, rescoped)
    return rescoped


__all__ = ["rescope_hv", "scenario_references", "shared_hv_reference"]
