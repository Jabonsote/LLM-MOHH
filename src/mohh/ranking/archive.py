"""Historical nondominated archive scoped to one scientific context."""

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

import numpy as np
from numpy.typing import NDArray

from mohh.fronts import nadir, update_front


@dataclass(frozen=True)
class ArchiveState:
    """Immutable archive snapshot for one instance and one MOEA context."""

    context_id: str
    fronts: Mapping[str, NDArray[np.float64]]
    consolidated: NDArray[np.float64]
    nadir: NDArray[np.float64]


def empty_archive(context_id: str) -> ArchiveState:
    """Create an empty archive that cannot be queried as a scientific result."""
    if not context_id:
        raise ValueError("context_id must not be empty")
    empty = np.empty((0, 0), dtype=np.float64)
    empty.setflags(write=False)
    return ArchiveState(context_id, MappingProxyType({}), empty, empty.copy())


def add_front(
    archive: ArchiveState,
    candidate_id: str,
    front: NDArray[np.float64],
) -> ArchiveState:
    """Return a new archive with one candidate front consolidated."""
    if not candidate_id:
        raise ValueError("candidate_id must not be empty")
    incoming = _front(front)
    previous = archive.fronts.get(candidate_id)
    fronts = dict(archive.fronts)
    fronts[candidate_id] = _readonly(incoming)
    consolidated = _consolidate(archive.consolidated, incoming, previous)
    reference = _readonly(nadir(consolidated))
    return ArchiveState(
        archive.context_id,
        MappingProxyType(fronts),
        _readonly(consolidated),
        reference,
    )


def _consolidate(
    consolidated: NDArray[np.float64],
    incoming: NDArray[np.float64],
    previous: NDArray[np.float64] | None,
) -> NDArray[np.float64]:
    if previous is not None:
        if previous.shape != incoming.shape:
            raise ValueError("candidate front cannot be replaced with another shape")
        consolidated = np.asarray(consolidated, dtype=np.float64)
        consolidated = consolidated[~_contains_rows(consolidated, previous)]
    if consolidated.size == 0:
        return incoming.copy()
    if consolidated.shape[1] != incoming.shape[1]:
        raise ValueError("archive objective counts must match")
    return update_front(consolidated, incoming)


def _contains_rows(
    values: NDArray[np.float64], rows: NDArray[np.float64]
) -> NDArray[np.bool_]:
    return np.array(
        [any(np.array_equal(value, row) for row in rows) for value in values]
    )


def _front(values: NDArray[np.float64]) -> NDArray[np.float64]:
    front = np.asarray(values, dtype=np.float64)
    if front.ndim != 2 or front.shape[0] == 0 or not np.isfinite(front).all():
        raise ValueError("front must be a nonempty finite matrix")
    return front


def _readonly(values: NDArray[np.float64]) -> NDArray[np.float64]:
    result = np.array(values, dtype=np.float64, copy=True)
    result.setflags(write=False)
    return result
