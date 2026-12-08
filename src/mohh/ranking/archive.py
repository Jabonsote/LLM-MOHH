"""Historical nondominated archive scoped to one scientific context."""

from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Mapping

import numpy as np
from numpy.typing import NDArray

from mohh.fronts import nadir
from mohh.ranking._archive_arrays import consolidate, validate_derived_values
from mohh.ranking._archive_arrays import front as _front
from mohh.ranking.models import readonly as _readonly


@dataclass(frozen=True)
class ArchiveState:
    """Immutable archive snapshot for one instance and one MOEA context."""

    context_id: str
    fronts: Mapping[str, NDArray[np.float64]]
    consolidated: NDArray[np.float64]
    nadir: NDArray[np.float64]

    def __post_init__(self) -> None:
        if not isinstance(self.context_id, str) or not self.context_id.strip():
            raise ValueError("context_id must not be empty")
        if not isinstance(self.fronts, Mapping):
            raise ValueError("archive fronts must be a mapping")
        validated = {key: _front(value) for key, value in self.fronts.items()}
        if any(not isinstance(key, str) or not key.strip() for key in validated):
            raise ValueError("archive candidate identity is invalid")
        if validated and len({value.shape[1] for value in validated.values()}) != 1:
            raise ValueError("archive objective counts must match")
        consolidated = np.asarray(self.consolidated, dtype=np.float64)
        reference = np.asarray(self.nadir, dtype=np.float64)
        validate_derived_values(validated, consolidated, reference)
        object.__setattr__(
            self,
            "fronts",
            MappingProxyType(
                {key: _readonly(value) for key, value in validated.items()}
            ),
        )
        object.__setattr__(self, "consolidated", _readonly(consolidated))
        object.__setattr__(self, "nadir", _readonly(reference))

    def to_payload(self) -> dict[str, Any]:
        """Return a JSON-compatible archive snapshot."""
        return {
            "context_id": self.context_id,
            "fronts": {key: value.tolist() for key, value in self.fronts.items()},
            "consolidated": self.consolidated.tolist(),
            "nadir": self.nadir.tolist(),
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "ArchiveState":
        """Restore an archive and verify its derived front and nadir."""
        if not isinstance(payload, Mapping):
            raise ValueError("archive payload must be a mapping")
        if set(payload) != {"context_id", "fronts", "consolidated", "nadir"}:
            raise ValueError("archive payload has an invalid structure")
        context_id = payload["context_id"]
        fronts = payload["fronts"]
        if not isinstance(context_id, str) or not isinstance(fronts, Mapping):
            raise ValueError("archive payload values are invalid")
        restored = empty_archive(context_id)
        if not fronts:
            if list(payload["consolidated"]) != [] or list(payload["nadir"]) != []:
                raise ValueError("empty archive derived values are inconsistent")
            return restored
        for candidate_id, candidate_front in fronts.items():
            if not isinstance(candidate_id, str) or not candidate_id.strip():
                raise ValueError("archive candidate identity is invalid")
            restored = add_front(restored, candidate_id, np.asarray(candidate_front))
        if not np.array_equal(
            restored.consolidated, np.asarray(payload["consolidated"])
        ):
            raise ValueError("archive consolidated front is inconsistent")
        if not np.array_equal(restored.nadir, np.asarray(payload["nadir"])):
            raise ValueError("archive nadir is inconsistent")
        return cls(
            restored.context_id,
            restored.fronts,
            restored.consolidated,
            restored.nadir,
        )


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
    if archive.fronts and any(
        value.shape[1] != incoming.shape[1] for value in archive.fronts.values()
    ):
        raise ValueError("archive objective counts must match")
    fronts = dict(archive.fronts)
    fronts[candidate_id] = _readonly(incoming)
    consolidated = _readonly(consolidate(fronts.values()))
    reference = _readonly(nadir(consolidated))
    return ArchiveState(
        archive.context_id,
        MappingProxyType(fronts),
        consolidated,
        reference,
    )
