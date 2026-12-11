"""Named mechanism profiles for the LLaMEA search.

A profile groups the optional mechanisms already declared by
:class:`~mohh.search.llamea.models.LLaMEAConfig` so a configuration can pick a
coherent set by name and override individual fields inline.

``cluster`` is the default: it mirrors the cluster configuration that produced
good operators (mechanism memory of 12, periodic prior refinement every 10
iterations). ``minimal`` keeps the historical behaviour with everything off.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping


@dataclass(frozen=True)
class MechanismProfile:
    """Named bundle of optional LLaMEA mechanism settings."""

    name: str
    settings: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("mechanism profile name is required")
        if not isinstance(self.settings, Mapping):
            raise ValueError("mechanism profile settings must be a mapping")

    def resolved(self, overrides: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Merge inline overrides on top of the profile defaults."""
        values = dict(self.settings)
        if overrides:
            values.update(overrides)
        return values


CLUSTER_PROFILE = MechanismProfile(
    "cluster",
    MappingProxyType(
        {
            "operator_memory": 12,
            "prior_every": 10,
            "diversity": True,
            "prompt_history": 8,
            "summary_every": 10,
        }
    ),
)
MINIMAL_PROFILE = MechanismProfile("minimal", MappingProxyType({}))

MECHANISM_PROFILES: dict[str, MechanismProfile] = {
    "cluster": CLUSTER_PROFILE,
    "minimal": MINIMAL_PROFILE,
}


def resolve_profile(name: str | None = None) -> MechanismProfile:
    """Resolve a mechanism profile by name, defaulting to the cluster profile."""
    key = name or "cluster"
    try:
        return MECHANISM_PROFILES[key]
    except KeyError as error:
        available = ", ".join(sorted(MECHANISM_PROFILES))
        raise ValueError(
            f"unknown mechanism profile {key!r}; available: {available}"
        ) from error
