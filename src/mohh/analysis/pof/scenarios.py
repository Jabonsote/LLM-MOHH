"""Scenario grouping and point preparation for the HV reference protocol."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from mohh.analysis.pof.io import PofFile
from mohh.core.fronts import nondominated

#: MOEA Benchmark scenario identity: (MOP, objectives, source POF row count).
ScenarioKey = tuple[str, int, int]


def _filter_nondominated(points: NDArray[np.float64]) -> NDArray[np.float64]:
    """Keep only non-dominated points (minimization)."""
    P = np.asarray(points, dtype=np.float64)
    if P.shape[0] <= 1:
        return P.copy()
    return nondominated(P)


def _front_points(pof: PofFile, filter_nondominated: bool) -> NDArray[np.float64]:
    """Points of one POF as the indicator sees them (optionally filtered)."""
    points = np.asarray(pof.points, dtype=np.float64)
    return _filter_nondominated(points) if filter_nondominated else points


def scenario_key(pof: PofFile) -> ScenarioKey | None:
    """Return the MOEA Benchmark ``(MOP, m, POF rows)`` key."""
    metadata = pof.metadata
    if metadata is None:
        return None
    source_n = pof.source_n_points
    row_count = pof.n_points if source_n is None else source_n
    return metadata.mop, metadata.n_obj, row_count


def group_scenarios(pofs: Sequence[PofFile]) -> dict[ScenarioKey, list[int]]:
    """Indices of the POFs of each metadata scenario (unmetadata ones excluded)."""
    groups: dict[ScenarioKey, list[int]] = {}
    for index, pof in enumerate(pofs):
        key = scenario_key(pof)
        if key is not None:
            groups.setdefault(key, []).append(index)
    return groups


def union_points(pofs: Sequence[PofFile], filtered: bool) -> NDArray[np.float64]:
    """Stack the points of every POF of a scenario group."""
    return np.vstack([_front_points(pof, filtered) for pof in pofs])


__all__ = [
    "ScenarioKey",
    "group_scenarios",
    "scenario_key",
    "union_points",
]
