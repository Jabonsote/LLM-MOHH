"""Historical nondominated archive scoped to one scientific context."""

from collections.abc import Iterable
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Mapping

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
        _validate_derived_values(validated, consolidated, reference)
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
        for candidate_id, front in fronts.items():
            if not isinstance(candidate_id, str) or not candidate_id.strip():
                raise ValueError("archive candidate identity is invalid")
            restored = add_front(restored, candidate_id, np.asarray(front))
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
    front: NDArray[np.float64],
) -> ArchiveState:
    """Return a new archive with one candidate front consolidated."""
    if not isinstance(candidate_id, str) or not candidate_id.strip():
        raise ValueError("candidate_id must not be empty")
    incoming = _front(front)
    if archive.fronts and any(
        value.shape[1] != incoming.shape[1] for value in archive.fronts.values()
    ):
        raise ValueError("archive objective counts must match")
    fronts = dict(archive.fronts)
    fronts[candidate_id] = _readonly(incoming)
    consolidated = _consolidate(fronts.values())
    reference = _readonly(nadir(consolidated))
    return ArchiveState(
        archive.context_id,
        MappingProxyType(fronts),
        _readonly(consolidated),
        reference,
    )


def _consolidate(fronts: Iterable[NDArray[np.float64]]) -> NDArray[np.float64]:
    values = list(fronts)
    if not values:
        raise ValueError("archive must contain at least one front")
    combined = np.vstack(values)
    return update_front(combined[:1], combined[1:]) if len(combined) > 1 else combined


def _validate_derived_values(
    fronts: Mapping[str, NDArray[np.float64]],
    consolidated: NDArray[np.float64],
    reference: NDArray[np.float64],
) -> None:
    if not fronts:
        if consolidated.shape != (0, 0) or reference.shape != (0,):
            raise ValueError("empty archive derived values are inconsistent")
        return
    if consolidated.ndim != 2 or consolidated.shape[0] == 0:
        raise ValueError("archive consolidated front is invalid")
    if reference.ndim != 1 or reference.shape[0] != consolidated.shape[1]:
        raise ValueError("archive nadir shape is invalid")
    expected = _consolidate(fronts.values())
    if not np.array_equal(consolidated, expected):
        raise ValueError("archive consolidated front is inconsistent")
    if not np.array_equal(reference, nadir(expected)):
        raise ValueError("archive nadir is inconsistent")


def _front(values: NDArray[np.float64]) -> NDArray[np.float64]:
    front = np.asarray(values, dtype=np.float64)
    if front.ndim != 2 or front.shape[0] == 0 or not np.isfinite(front).all():
        raise ValueError("front must be a nonempty finite matrix")
    return front


def _readonly(values: NDArray[np.float64]) -> NDArray[np.float64]:
    result = np.array(values, dtype=np.float64, copy=True)
    result.setflags(write=False)
    return result
