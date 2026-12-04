"""Trusted primitive registry used by the bounded GE interpreter."""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from mohh.operators.permutation import PairOperator, permutation_pair


@dataclass(frozen=True)
class Primitive:
    name: str
    representation: str
    arity: int
    implementation: PairOperator

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("primitive name is required")
        if not isinstance(self.representation, str) or not self.representation.strip():
            raise ValueError("primitive representation is required")
        if type(self.arity) is not int or self.arity < 1:
            raise ValueError("primitive arity must be a positive integer")
        if not callable(self.implementation):
            raise TypeError("primitive implementation must be callable")


class PrimitiveRegistry:
    """Immutable registry of trusted primitive implementations."""

    def __init__(self, values: Mapping[str, Primitive] | None = None) -> None:
        self._values = MappingProxyType(dict(values or {}))

    def register(self, value: Primitive) -> "PrimitiveRegistry":
        if not isinstance(value, Primitive):
            raise TypeError("primitive registration must be a Primitive")
        if value.name in self._values:
            raise ValueError(f"primitive already registered: {value.name}")
        values = dict(self._values)
        values[value.name] = value
        return PrimitiveRegistry(values)

    def names(self) -> tuple[str, ...]:
        return tuple(self._values)

    def resolve(self, name: str) -> Primitive:
        try:
            return self._values[name]
        except KeyError as error:
            raise ValueError(f"unknown primitive: {name}") from error


def default_primitive_registry() -> PrimitiveRegistry:
    return PrimitiveRegistry(
        {
            name: Primitive(name, "permutation", 2, permutation_pair(name))
            for name in ("cx", "pmx", "ox")
        }
    )


_DEFAULT_REGISTRY = default_primitive_registry()


def primitive(name: str, registry: PrimitiveRegistry = _DEFAULT_REGISTRY) -> Primitive:
    """Resolve only explicitly registered, trusted primitives."""
    return registry.resolve(name)


def available_primitives() -> tuple[str, ...]:
    return _DEFAULT_REGISTRY.names()
