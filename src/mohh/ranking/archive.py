"""Historical nondominated archive scoped to one scientific context."""

from collections.abc import Mapping
from types import MappingProxyType

import numpy as np
from numpy.typing import NDArray

from mohh.core.fronts import nadir
from mohh.ranking._archive_arrays import consolidate
from mohh.ranking._archive_arrays import front as _front
from mohh.ranking._archive_state import ArchiveState
from mohh.ranking.models import readonly as _readonly


def empty_archive(context_id: str) -> ArchiveState:
    """Create an empty archive that cannot be queried as a scientific result."""
    if not isinstance(context_id, str) or not context_id.strip():
        raise ValueError("context_id must not be empty")
    empty = np.empty((0, 0), dtype=np.float64)
    empty.setflags(write=False)
    nadir_value = np.empty((0,), dtype=np.float64)
    nadir_value.setflags(write=False)
    return ArchiveState(context_id, MappingProxyType({}), empty, nadir_value)


def add_front(
    archive: ArchiveState,
    candidate_id: str,
    candidate_front: NDArray[np.float64],
) -> ArchiveState:
    """Return a new archive with one candidate front consolidated."""
    if not isinstance(candidate_id, str) or not candidate_id.strip():
        raise ValueError("candidate_id must not be empty")
    incoming = _front(candidate_front)
    return add_fronts(archive, {candidate_id: incoming})


def add_fronts(
    archive: ArchiveState,
    candidate_fronts: Mapping[str, NDArray[np.float64]],
) -> ArchiveState:
    """Add several candidate fronts with one consolidated archive rebuild."""
    if not candidate_fronts:
        return archive
    fronts = dict(archive.fronts)
    for candidate_id, candidate_front in candidate_fronts.items():
        if not isinstance(candidate_id, str) or not candidate_id.strip():
            raise ValueError("candidate_id must not be empty")
        fronts[candidate_id] = _readonly(_front(candidate_front))
    # Derive both values once, then hand them to the trusted constructor:
    # ArchiveState(...) would recompute consolidate() and nadir() from the same
    # fronts, doubling this O(n^2) work on every insertion.
    consolidated = _readonly(consolidate(fronts.values()))
    reference = _readonly(nadir(consolidated))
    return ArchiveState._trusted(
        archive.context_id,
        MappingProxyType(fronts),
        consolidated,
        reference,
    )


__all__ = ["ArchiveState", "add_front", "add_fronts", "empty_archive"]
