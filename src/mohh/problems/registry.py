"""Small immutable registry for trusted problem builders."""

from collections.abc import Callable, Mapping
from types import MappingProxyType

from mohh.problems.contracts import Problem

ProblemBuilder = Callable[..., Problem]


class ProblemRegistry:
    """Explicit composition registry without global mutable state."""

    def __init__(self, values: Mapping[str, ProblemBuilder] | None = None) -> None:
        self._values = MappingProxyType(dict(values or {}))

    def register(self, name: str, builder: ProblemBuilder) -> "ProblemRegistry":
        if not name or name in self._values:
            raise ValueError(f"problem already registered: {name}")
        values = dict(self._values)
        values[name] = builder
        return ProblemRegistry(values)

    def names(self) -> tuple[str, ...]:
        return tuple(self._values)

    def build(self, name: str, **parameters: object) -> Problem:
        try:
            return self._values[name](**parameters)
        except KeyError as error:
            raise ValueError(
                f"unknown problem {name!r}; available: {self.names()}"
            ) from error
