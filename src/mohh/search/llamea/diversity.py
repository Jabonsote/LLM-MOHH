"""Behavioral descriptors for LLM-proposed permutation operators."""

from __future__ import annotations

import re
from typing import TypeVar

S = TypeVar("S")

OPERATOR_FAMILIES = ("order", "position", "cycle", "adjacency", "exploratory")

_FAMILY_MARKERS = {
    "cycle": ("cycle", "ciclo"),
    "position": ("position", "pos"),
    "adjacency": ("edge", "adjacen", "neighbor", "vecin"),
    "order": ("order", "orden", "ox", "obx"),
}


def operator_family(source: str) -> str:
    """Classify a proposed operator by the permutation structure it preserves."""
    lowered = source.lower()
    for family, markers in _FAMILY_MARKERS.items():
        if any(marker in lowered for marker in markers):
            return family
    return "exploratory"


def least_used_family(history: tuple[str, ...]) -> str:
    """Return the family with the fewest attempts, preserving a stable order."""
    counts = {family: history.count(family) for family in OPERATOR_FAMILIES}
    return min(OPERATOR_FAMILIES, key=lambda family: counts[family])


def repeated_incumbent(history: tuple[str, ...], limit: int = 2) -> bool:
    """Whether the last ``limit`` attempts all targeted the same family."""
    if limit < 1 or len(history) < limit:
        return False
    tail = history[-limit:]
    return len(set(tail)) == 1


def fingerprint_source(source: str) -> str:
    """Stable short fingerprint of an operator source for lineage records."""
    return re.sub(r"\s+", " ", source).strip()[:64]


def record_operator_family(state: S, proposal: object) -> S:
    """Append the proposal family to the resumable search state."""
    from dataclasses import replace

    source = getattr(proposal, "source", "")
    family = operator_family(source if isinstance(source, str) else "")
    return replace(  # type: ignore[type-var]
        state,
        operator_families=(*getattr(state, "operator_families", ()), family),
    )
