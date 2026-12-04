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
        if not name:
            raise ValueError("problem name is required")
        if name in self._values:
            raise ValueError(f"problem already registered: {name}")
        if not callable(builder):
            raise TypeError("problem builder must be callable")
        values = dict(self._values)
        values[name] = builder
        return ProblemRegistry(values)

    def names(self) -> tuple[str, ...]:
        return tuple(self._values)

    def build(self, name: str, **parameters: object) -> Problem:
        try:
            builder = self._values[name]
        except KeyError as error:
            raise ValueError(
                f"unknown problem {name!r}; available: {self.names()}"
            ) from error
        return builder(**parameters)


def default_problem_registry() -> ProblemRegistry:
    """Build the standard trusted problem registry without global state."""
    from mohh.problems.mqap import MQAP

    return ProblemRegistry().register("mqap", MQAP)
