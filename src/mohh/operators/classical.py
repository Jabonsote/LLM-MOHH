"""Backward-compatible exports for the original classical module."""

from mohh.adapters.pymoo_crossover import PermutationCrossover
from mohh.operators.permutation import (
    cycle_child,
    ordered_child,
    pmx_child,
)
from mohh.operators.registry import permutation_operator

__all__ = [
    "PermutationCrossover",
    "cycle_child",
    "ordered_child",
    "pmx_child",
    "permutation_operator",
]
