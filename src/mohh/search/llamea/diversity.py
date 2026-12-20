"""Behavioral descriptors for LLM-proposed permutation operators.

References:
- H. Ye, J. Wang, Z. Cao, F. Berto, C. Hua, H. Kim, J. Park, G. Song, "ReEvo:
  Large Language Models as Hyper-Heuristics with Reflective Evolution",
  NeurIPS 2024 (https://arxiv.org/abs/2402.01145).
- P. V. T. Dat, L. Doan, H. T. T. Binh, "HSEvo: Elevating Automatic Heuristic
  Design with Diversity-Driven Harmony Search and Genetic Algorithm Using
  LLMs", AAAI 2025 (https://arxiv.org/abs/2412.14995).
"""

from __future__ import annotations

import ast
import re
from typing import TypeVar

S = TypeVar("S")

OPERATOR_FAMILIES = ("order", "position", "cycle", "adjacency")

_FAMILY_MARKERS = {
    "cycle": ("cycle", "cycles", "ciclo"),
    "position": ("position", "pos"),
    "adjacency": ("edge", "adjacency", "adjacent", "neighbor", "vecin"),
    "order": ("order", "orden", "ox", "obx"),
}


def operator_family(source: str, description: str = "") -> str:
    """Classify a proposed operator by the permutation structure it preserves."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return "unknown"
    names = " ".join(n.id for n in ast.walk(tree) if isinstance(n, ast.Name))
    for text in (names, description):
        words = set(re.findall(r"[a-z]+", text.lower()))
        for family, markers in _FAMILY_MARKERS.items():
            if words.intersection(markers):
                return family
    return "unknown"


def least_used_family(history: tuple[str, ...]) -> str:
    """Return the least-used actionable family, ignoring unknown classifications."""
    counts = {
        family: sum(observed == family for observed in history)
        for family in OPERATOR_FAMILIES
    }
    least_used = min(counts.values())
    choices = tuple(
        family for family in OPERATOR_FAMILIES if counts[family] == least_used
    )
    return choices[len(history) % len(choices)]


def repeated_incumbent(history: tuple[str, ...], limit: int = 2) -> bool:
    """Whether the last ``limit`` attempts all targeted the same family."""
    if limit < 1 or len(history) < limit:
        return False
    tail = history[-limit:]
    return len(set(tail)) == 1


def record_operator_family(state: S, proposal: object, description: str = "") -> S:
    """Append the proposal family to the resumable search state."""
    from dataclasses import replace

    source = getattr(proposal, "source", "")
    family = operator_family(source if isinstance(source, str) else "", description)
    return replace(  # type: ignore[type-var]
        state,
        operator_families=(*getattr(state, "operator_families", ()), family),
    )
