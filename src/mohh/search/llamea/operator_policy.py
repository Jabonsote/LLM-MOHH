"""Weighted proposal-operator policy for the LLaMEA loop.

The ``cluster`` policy mirrors the cluster configuration that worked well:
``refine`` and ``redesign`` share the budget (0.5/0.5), and when two parents
are available ``combine`` joins with 0.35/0.35/0.30. The ``minimal`` policy
keeps the historical create/refine behaviour.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from typing import Literal

OperatorName = Literal["refine", "redesign", "combine"]


@dataclass(frozen=True)
class OperatorPolicy:
    """Named weighted mix of proposal operators."""

    name: str
    weights: tuple[tuple[OperatorName, float], ...]

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("operator policy name is required")
        if not self.weights:
            raise ValueError("operator policy needs at least one operator")
        names = [name for name, _ in self.weights]
        if len(set(names)) != len(names):
            raise ValueError("operator policy operators must be unique")
        for _, weight in self.weights:
            if not 0.0 <= weight <= 1.0:
                raise ValueError("operator weights must be between zero and one")
        total = sum(weight for _, weight in self.weights)
        if abs(total - 1.0) > 1e-9:
            raise ValueError("operator weights must sum to one")

    def weights_for(self, two_parents: bool) -> tuple[tuple[OperatorName, float], ...]:
        """Return the effective weights for the available parent count."""
        if two_parents:
            return self.weights
        return tuple(
            (name, weight) for name, weight in self.weights if name != "combine"
        )

    def choose(self, seed: int, iteration: int, two_parents: bool) -> OperatorName:
        """Pick an operator deterministically from the seed and iteration."""
        if type(seed) is not int or seed < 0:
            raise ValueError("operator policy seed must be non-negative")
        if type(iteration) is not int or iteration < 0:
            raise ValueError("operator policy iteration must be non-negative")
        effective = self.weights_for(two_parents)
        total = sum(weight for _, weight in effective)
        digest = sha256(f"{self.name}-operator-v1:{seed}:{iteration}".encode()).digest()
        point = (int.from_bytes(digest[:4], "big") / 2**32) * total
        cumulative = 0.0
        for name, weight in effective:
            cumulative += weight
            if point < cumulative:
                return name
        return effective[-1][0]


MINIMAL_POLICY = OperatorPolicy("minimal", (("refine", 0.5), ("redesign", 0.5)))
CLUSTER_POLICY = OperatorPolicy(
    "cluster", (("refine", 0.35), ("redesign", 0.35), ("combine", 0.30))
)

OPERATOR_POLICIES: dict[str, OperatorPolicy] = {
    "minimal": MINIMAL_POLICY,
    "cluster": CLUSTER_POLICY,
}


def resolve_policy(name: str | None = None) -> OperatorPolicy:
    """Resolve an operator policy by name, defaulting to the cluster policy."""
    key = name or "cluster"
    try:
        return OPERATOR_POLICIES[key]
    except KeyError as error:
        available = ", ".join(sorted(OPERATOR_POLICIES))
        raise ValueError(
            f"unknown operator policy {key!r}; available: {available}"
        ) from error
