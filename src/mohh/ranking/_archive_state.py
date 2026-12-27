"""Immutable archive snapshot with validated, frozen derived front and nadir."""

from dataclasses import dataclass
from functools import cached_property
from types import MappingProxyType
from typing import Any, Mapping

import numpy as np
import rfc8785
from numpy.typing import NDArray

from mohh.core.identity import canonical_config
from mohh.ranking._archive_arrays import (
    consolidate,
    validate_derived_values,
)
from mohh.ranking._archive_arrays import front as _front
from mohh.ranking._archive_arrays import (
    nadir as nadir,
)
from mohh.ranking._archive_payload import (
    validate_empty_payload,
    validate_payload,
    validate_restored,
)
from mohh.ranking.models import readonly as _readonly


def immutable_front(value: NDArray[np.float64]) -> NDArray[np.float64]:
    """An immutable owner prevents callers re-enabling writes to shared rows."""
    return np.frombuffer(value.tobytes(), dtype=np.float64).reshape(value.shape)


@dataclass(frozen=True)
class ArchiveState:
    """Immutable archive snapshot for one instance and one MOEA context."""

    context_id: str
    fronts: Mapping[str, NDArray[np.float64]]
    consolidated: NDArray[np.float64]
    nadir: NDArray[np.float64]

    def __post_init__(self) -> None:
        self._validate_identity()
        if not isinstance(self.fronts, Mapping):
            raise ValueError("archive fronts must be a mapping")
        validated = {key: _front(value) for key, value in self.fronts.items()}
        if any(not isinstance(key, str) or not key.strip() for key in validated):
            raise ValueError("archive candidate identity is invalid")
        consolidated = np.asarray(self.consolidated, dtype=np.float64)
        reference = np.asarray(self.nadir, dtype=np.float64)
        validate_derived_values(validated, consolidated, reference)
        self._freeze(validated, consolidated, reference)

    def _validate_identity(self) -> None:
        if not isinstance(self.context_id, str) or not self.context_id.strip():
            raise ValueError("context_id must not be empty")

    @cached_property
    def encoded_fronts(self) -> Mapping[str, bytes]:
        return MappingProxyType(
            {key: _encode_front(key, value) for key, value in self.fronts.items()}
        )

    def _freeze(
        self,
        validated: Mapping[str, NDArray[np.float64]],
        consolidated: NDArray[np.float64],
        reference: NDArray[np.float64],
    ) -> None:
        object.__setattr__(
            self,
            "fronts",
            MappingProxyType(
                {key: immutable_front(value) for key, value in validated.items()}
            ),
        )
        object.__setattr__(self, "consolidated", _readonly(consolidated))
        object.__setattr__(self, "nadir", _readonly(reference))

    @classmethod
    def _trusted(
        cls,
        context_id: str,
        fronts: Mapping[str, NDArray[np.float64]],
        consolidated: NDArray[np.float64],
        reference: NDArray[np.float64],
    ) -> "ArchiveState":
        """Build a snapshot whose derived values were just computed from fronts.

        Only add_front uses this: it derives ``consolidated`` and ``nadir`` from
        exactly these fronts, so recomputing them in __post_init__ would repeat
        the same O(n^2) work. The public constructor keeps full validation.
        """
        state = object.__new__(cls)
        object.__setattr__(state, "context_id", context_id)
        state._validate_identity()
        # Both internal builders supply owned read-only fronts.
        object.__setattr__(state, "fronts", fronts)
        object.__setattr__(state, "consolidated", _readonly(consolidated))
        object.__setattr__(state, "nadir", _readonly(reference))
        return state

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
        validate_payload(payload)
        if not payload["fronts"]:
            validate_empty_payload(payload)
            return cls._trusted(
                payload["context_id"],
                MappingProxyType({}),
                np.empty((0, 0), dtype=np.float64),
                np.empty((0,), dtype=np.float64),
            )
        fronts = {
            key: immutable_front(_front(np.asarray(value, dtype=np.float64)))
            for key, value in payload["fronts"].items()
        }
        consolidated = _readonly(consolidate(fronts.values()))
        # Canonical JSON sorts candidate keys, changing first-occurrence order.
        # Preserve the saved order only after verifying every row and multiplicity.
        saved = np.asarray(payload["consolidated"])
        if saved.shape == consolidated.shape and not np.array_equal(
            saved, consolidated
        ):
            if sorted(saved.tolist()) == sorted(consolidated.tolist()):
                consolidated = _readonly(saved.astype(np.float64))
        restored: ArchiveState = cls._trusted(
            payload["context_id"],
            MappingProxyType(fronts),
            consolidated,
            _readonly(nadir(consolidated)),
        )
        validate_restored(restored, payload)
        return restored


def _encode_front(key: str, value: NDArray[np.float64]) -> bytes:
    canonical_config({key: None})  # Apply the same identity key restrictions.
    return rfc8785.dumps({key: value.tolist()})[1:-1]
