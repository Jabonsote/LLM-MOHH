"""Small immutable registry for trusted problem builders."""

from collections.abc import Callable, Mapping
from pathlib import Path
from types import MappingProxyType

from mohh.problems.contracts import Problem

ProblemBuilder = Callable[..., Problem]


class ProblemRegistry:
    """Explicit composition registry without global mutable state."""

    def __init__(self, values: Mapping[str, ProblemBuilder] | None = None) -> None:
        entries = dict(values or {})
        if any(not isinstance(name, str) or not name.strip() for name in entries):
            raise ValueError("problem names must be nonempty strings")
        if any(not callable(builder) for builder in entries.values()):
            raise TypeError("problem builder must be callable")
        self._values = MappingProxyType(entries)

    def register(self, name: str, builder: ProblemBuilder) -> "ProblemRegistry":
        """Return a new registry including ``name``; duplicates are rejected."""
        if not isinstance(name, str) or not name.strip():
            raise ValueError("problem name must be a nonempty string")
        if name in self._values:
            raise ValueError(f"problem already registered: {name}")
        if not callable(builder):
            raise TypeError("problem builder must be callable")
        values = dict(self._values)
        values[name] = builder
        return ProblemRegistry(values)

    def names(self) -> tuple[str, ...]:
        """Return the registered problem names in registration order."""
        return tuple(self._values)

    def build(self, name: str, **parameters: object) -> Problem:
        """Instantiate a registered problem and check it satisfies the contract.

        Raises ``ValueError`` for an unknown name and ``TypeError`` when the
        builder returns an object missing the required problem attributes.
        """
        try:
            builder = self._values[name]
        except KeyError as error:
            raise ValueError(
                f"unknown problem {name!r}; available: {self.names()}"
            ) from error
        problem = builder(**parameters)
        if not _is_problem(problem):
            raise TypeError("problem builder returned an incompatible object")
        return problem


def _is_problem(value: object) -> bool:
    evaluate = getattr(value, "evaluate", None)
    n_var = getattr(value, "n_var", None)
    n_obj = getattr(value, "n_obj", None)
    representation = getattr(value, "representation", None)
    return (
        callable(evaluate)
        and type(n_var) is int
        and type(n_obj) is int
        and n_var > 0
        and n_obj > 0
        and isinstance(representation, str)
        and bool(representation.strip())
    )


def _mqap_from_parameters(**parameters: object) -> Problem:
    """Build MQAP from inline matrices or from one Knowles--Corne file."""
    from mohh.problems.kc import load_kc
    from mohh.problems.mqap import MQAP

    path = parameters.pop("path", None)
    if path is None:
        return MQAP(**parameters)  # type: ignore[arg-type]
    if parameters:
        raise ValueError("mqap accepts path or distance/flows, not both")
    if not isinstance(path, (str, Path)):
        raise ValueError("mqap path must be a file path")
    return load_kc(Path(path))


def default_problem_registry() -> ProblemRegistry:
    """Build the standard trusted problem registry without global state."""
    return ProblemRegistry().register("mqap", _mqap_from_parameters)
