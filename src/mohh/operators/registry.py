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
    first_child,
    ordered_pair,
    pmx_pair,
    position_based_pair,
    precedence_preservative_pair,
    uniform_order_based_pair,
)

OPERATORS: Mapping[str, Operator] = MappingProxyType(
    {
        "cx": _cycle,
        "pmx": _pmx,
        "ox": _ox,
        "uobx": first_child(uniform_order_based_pair),
        "pbx": first_child(position_based_pair),
        "ppx": first_child(precedence_preservative_pair),
    }
)
PAIR_OPERATORS: Mapping[str, PairOperator] = MappingProxyType(
    {
        "cx": cycle_pair,
        "pmx": pmx_pair,
        "ox": ordered_pair,
        "uobx": uniform_order_based_pair,
        "pbx": position_based_pair,
        "ppx": precedence_preservative_pair,
    }
)


class OperatorRegistry:
    """Persistent registry for trusted permutation operators."""

    def __init__(
        self,
        operators: Mapping[str, Operator] | None = None,
        pair_operators: Mapping[str, PairOperator] | None = None,
    ) -> None:
        operator_values = dict(operators or {})
        pair_values = dict(pair_operators or {})
        if set(operator_values) != set(pair_values):
            raise ValueError("operator and pair registries must declare the same names")
        if any(not isinstance(name, str) or not name for name in operator_values):
            raise ValueError("operator names must be nonempty")
        if any(not callable(value) for value in operator_values.values()) or any(
            not callable(value) for value in pair_values.values()
        ):
            raise TypeError("registered operators must be callable")
        self._operators = MappingProxyType(operator_values)
        self._pair_operators = MappingProxyType(pair_values)

    def register(
        self, name: str, operator: Operator, pair_operator: PairOperator
    ) -> "OperatorRegistry":
        if not isinstance(name, str) or not name:
            raise ValueError(f"operator already registered: {name}")
        if name in self._operators or name in self._pair_operators:
            raise ValueError(f"operator already registered: {name}")
        if not callable(operator) or not callable(pair_operator):
            raise TypeError("registered operators must be callable")
        operators = dict(self._operators)
        pairs = dict(self._pair_operators)
        operators[name] = operator
        pairs[name] = pair_operator
        return OperatorRegistry(operators, pairs)

    def with_pair(self, name: str, pair_operator: PairOperator) -> "OperatorRegistry":
        """Register a pair operator and its single-child view."""
        return self.register(name, first_child(pair_operator), pair_operator)

    def names(self) -> tuple[str, ...]:
        return tuple(self._operators)

    def operator(self, name: str) -> Operator:
        try:
            return self._operators[name]
        except KeyError as error:
            raise ValueError(f"unsupported crossover: {name}") from error

    def pair(self, name: str) -> PairOperator:
        try:
            return self._pair_operators[name]
        except KeyError as error:
            raise ValueError(f"unsupported crossover: {name}") from error


def default_operator_registry() -> OperatorRegistry:
    """Build the standard registry without mutable global state."""
    return OperatorRegistry(OPERATORS, PAIR_OPERATORS)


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
