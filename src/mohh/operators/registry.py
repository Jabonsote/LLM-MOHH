"""Immutable composition registry for trusted permutation operators."""

from types import MappingProxyType
from typing import Mapping

from mohh.operators.permutation import (
    Operator,
    PairOperator,
    _cycle,
    _ox,
    _pmx,
    cycle_pair,
    ordered_pair,
    pmx_pair,
)

OPERATORS: Mapping[str, Operator] = MappingProxyType(
    {"cx": _cycle, "pmx": _pmx, "ox": _ox}
)
PAIR_OPERATORS: Mapping[str, PairOperator] = MappingProxyType(
    {"cx": cycle_pair, "pmx": pmx_pair, "ox": ordered_pair}
)


def available_operators() -> tuple[str, ...]:
    return tuple(OPERATORS)


def permutation_operator(name: str) -> Operator:
    try:
        return OPERATORS[name]
    except KeyError as error:
        raise ValueError(f"unsupported crossover: {name}") from error


def permutation_pair(name: str) -> PairOperator:
    try:
        return PAIR_OPERATORS[name]
    except KeyError as error:
        raise ValueError(f"unsupported crossover: {name}") from error
