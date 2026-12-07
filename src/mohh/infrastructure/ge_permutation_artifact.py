"""Content-addressed description of a GE primitive composition."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256

import rfc8785

_SCHEMA = "ge-permutation-composition-1"
_PRIMITIVE_SET_ID = "mohh-default-permutation-primitives-1"


@dataclass(frozen=True, slots=True)
class GEPermutationArtifact:
    """Inert GE phenotype bound to the trusted primitive-set contract."""

    phenotype: tuple[str, ...]
    primitive_set_id: str = _PRIMITIVE_SET_ID
    schema: str = _SCHEMA

    def __post_init__(self) -> None:
        if self.schema != _SCHEMA:
            raise ValueError("unsupported GE permutation artifact schema")
        if self.primitive_set_id != _PRIMITIVE_SET_ID:
            raise ValueError("unsupported GE primitive set")
        if (
            not isinstance(self.phenotype, tuple)
            or not self.phenotype
            or any(
                not isinstance(item, str) or not item.strip() for item in self.phenotype
            )
        ):
            raise ValueError("GE permutation phenotype must contain primitive names")

    @classmethod
    def create(cls, phenotype: tuple[str, ...]) -> GEPermutationArtifact:
        """Create an inert artifact; primitive resolution happens separately."""
        return cls(phenotype)

    @classmethod
    def from_payload(cls, payload: object) -> GEPermutationArtifact:
        """Decode a strict JSON-compatible content-addressed artifact."""
        if not isinstance(payload, dict) or set(payload) != {
            "schema",
            "primitive_set_id",
            "phenotype",
        }:
            raise ValueError("GE permutation artifact has an invalid structure")
        phenotype = payload["phenotype"]
        if (
            type(payload["schema"]) is not str
            or type(payload["primitive_set_id"]) is not str
            or not isinstance(phenotype, list)
            or any(type(item) is not str for item in phenotype)
        ):
            raise ValueError("GE permutation artifact fields have invalid types")
        return cls(
            phenotype=tuple(phenotype),
            primitive_set_id=payload["primitive_set_id"],
            schema=payload["schema"],
        )

    def to_payload(self) -> dict[str, str | list[str]]:
        """Return the complete JSON-serializable artifact descriptor."""
        return {
            "schema": self.schema,
            "primitive_set_id": self.primitive_set_id,
            "phenotype": list(self.phenotype),
        }

    @property
    def artifact_sha256(self) -> str:
        """Hash the canonical artifact payload."""
        return sha256(rfc8785.dumps(self.to_payload())).hexdigest()
