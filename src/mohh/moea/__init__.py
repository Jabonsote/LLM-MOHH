"""Typed adapters for multiobjective evolutionary algorithms."""

from mohh.moea.contracts import Moea, MoeaResult
from mohh.moea.moead import MoeadAdapter, MoeadConfig

MoeadResult = MoeaResult

__all__ = ["Moea", "MoeaResult", "MoeadAdapter", "MoeadConfig", "MoeadResult"]
