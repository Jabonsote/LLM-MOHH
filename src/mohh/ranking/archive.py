"""Historical nondominated archive scoped to one scientific context."""

from collections.abc import Mapping
from types import MappingProxyType

import numpy as np
from numpy.typing import NDArray

from mohh.core.fronts import nadir
from mohh.ranking._archive_arrays import consolidate
from mohh.ranking._archive_arrays import front as _front
from mohh.ranking._archive_state import ArchiveState, _encode_front, immutable_front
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
    replaced = False
    incoming: list[NDArray[np.float64]] = []
    for candidate_id, candidate_front in candidate_fronts.items():
        if not isinstance(candidate_id, str) or not candidate_id.strip():
            raise ValueError("candidate_id must not be empty")
        if candidate_id in fronts:
            replaced = True
        validated = immutable_front(_front(candidate_front))
        fronts[candidate_id] = validated
        incoming.append(validated)
    # A new candidate cannot remove points from the existing consolidated
    # front. Reuse it and only compare the incoming fronts in that common case.
    if archive.consolidated.size and not replaced:
        consolidated = _readonly(consolidate((archive.consolidated, *incoming)))
    else:
        consolidated = _readonly(consolidate(fronts.values()))
    # Derive both values once, then hand them to the trusted constructor:
    # ArchiveState(...) would recompute consolidate() and nadir() from the same
    # fronts, doubling this O(n^2) work on every insertion.
    reference = _readonly(nadir(consolidated))
    updated = ArchiveState._trusted(
        archive.context_id,
        MappingProxyType(fronts),
        consolidated,
        reference,
    )
    if "encoded_fronts" in archive.__dict__:
        encoded = dict(archive.encoded_fronts)
        for key in candidate_fronts:
            encoded[key] = _encode_front(key, fronts[key])
        object.__setattr__(updated, "encoded_fronts", MappingProxyType(encoded))
    return updated


__all__ = ["ArchiveState", "add_front", "add_fronts", "empty_archive"]
