"""Trusted primitive registry used by the bounded GE interpreter."""

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

from mohh.operators.permutation import PairOperator, permutation_pair


@dataclass(frozen=True)
class Primitive:
    name: str
    representation: str
    arity: int
    implementation: PairOperator


_PRIMITIVES: Mapping[str, Primitive] = MappingProxyType(
    {
        name: Primitive(name, "permutation", 2, permutation_pair(name))
        for name in ("cx", "pmx", "ox")
    }
)


def primitive(name: str) -> Primitive:
    """Resolve only explicitly registered, trusted primitives."""
    try:
        return _PRIMITIVES[name]
    except KeyError as error:
        raise ValueError(f"unknown primitive: {name}") from error


def available_primitives() -> tuple[str, ...]:
    return tuple(_PRIMITIVES)
