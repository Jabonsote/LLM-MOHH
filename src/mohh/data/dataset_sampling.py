"""Reproducible instance selection for every generator that consumes datasets.

A generator declares an ordered list of instances. ``select_instances``
returns a deterministic subset of it according to a registered strategy:

- ``all``: every instance (the default, 100% of the dataset).
- ``random``: a mini-batch of ``round(fraction * N)`` instances drawn with a
  fixed seed.
- ``incremental``: nested prefixes of ``round(factor * N)`` instances for a
  growing training schedule (e.g. 0.1, 0.25, 0.5, 0.75, 1.0).
- ``decremental``: the leading ``round(fraction * N)`` instances, a shrinking
  schedule that keeps the leading (most representative) instances.

The selection is deterministic for a given (mode, fraction, seed, instances),
so it can be recorded in a resolved configuration and reproduced exactly.

New strategies are plain functions registered with ``register_selection``:
they receive the ordered instances, the fraction and the seed, and return the
selected tuple. Nothing else in the codebase needs to change.

References:
- M. D. McKay, R. J. Beckman, W. J. Conover, "A Comparison of Three Methods
  for Selecting Values of Input Variables in the Analysis of Output from a
  Computer Code", Technometrics 21(2), 1979 -- Latin hypercube sampling, the
  generator behind the synthetic instances.
- J. D. Knowles, D. W. Corne, "Instance Generators and Test Suites for the
  Multiobjective Quadratic Assignment Problem", EMO 2003 -- mQAP instance
  families and parameter ranges.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Mapping, TypeVar

import numpy as np

T = TypeVar("T")

SelectionStrategy = Callable[[Sequence[Any], float, int], tuple[Any, ...]]


def _all(instances: Sequence[T], fraction: float, seed: int) -> tuple[T, ...]:
    del fraction, seed
    return tuple(instances)


def _random(instances: Sequence[T], fraction: float, seed: int) -> tuple[T, ...]:
    count = len(instances)
    size = min(count, max(1, round(fraction * count)))
    indices = np.random.default_rng(seed).choice(count, size=size, replace=False)
    return tuple(instances[int(index)] for index in sorted(indices))


def _incremental(instances: Sequence[T], fraction: float, seed: int) -> tuple[T, ...]:
    del seed
    size = min(len(instances), max(1, round(fraction * len(instances))))
    return tuple(instances[:size])


def _decremental(instances: Sequence[T], fraction: float, seed: int) -> tuple[T, ...]:
    del seed
    size = min(len(instances), max(1, round(fraction * len(instances))))
    return tuple(instances[:size])


BUILTIN_STRATEGIES: Mapping[str, SelectionStrategy] = MappingProxyType(
    {
        "all": _all,
        "random": _random,
        "incremental": _incremental,
        "decremental": _decremental,
    }
)
SELECTION_MODES = tuple(BUILTIN_STRATEGIES)

_registered: dict[str, SelectionStrategy] = {}


def register_selection(name: str, strategy: SelectionStrategy) -> None:
    """Register (or replace) a selection strategy under ``name``.

    A developer adding a new mini-batch policy only needs this call, e.g. from
    an extension module imported at startup:

        register_selection("stratified", my_strategy)

    The strategy receives ``(instances, fraction, seed)`` and must return a
    deterministic tuple of the instances (in the original order).
    """
    if not isinstance(name, str) or not name.strip():
        raise ValueError("selection strategy name must be a nonempty string")
    if not callable(strategy):
        raise TypeError("selection strategy must be callable")
    _registered[name] = strategy


def available_selections() -> tuple[str, ...]:
    """Names of every builtin and registered strategy."""
    return (*BUILTIN_STRATEGIES, *sorted(_registered))


def selection_strategy(name: str) -> SelectionStrategy:
    """Resolve a strategy by name, preferring explicit registrations."""
    if name in _registered:
        return _registered[name]
    try:
        return BUILTIN_STRATEGIES[name]
    except KeyError as error:
        available = ", ".join(available_selections())
        raise ValueError(
            f"unknown selection mode {name!r}; available: {available}"
        ) from error


@dataclass(frozen=True)
class DatasetSelection:
    """Declared subset policy recorded in a resolved configuration."""

    mode: str = "all"
    fraction: float = 1.0
    seed: int = 0

    def __post_init__(self) -> None:
        if self.mode not in available_selections():
            raise ValueError(f"selection mode must be one of {available_selections()}")
        if (
            isinstance(self.fraction, bool)
            or not isinstance(self.fraction, (int, float))
            or not 0.0 < float(self.fraction) <= 1.0
        ):
            raise ValueError("selection fraction must be in (0, 1]")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("selection seed must be a non-negative integer")
        object.__setattr__(self, "fraction", float(self.fraction))

    def to_mapping(self) -> dict[str, object]:
        """Return the JSON-compatible form recorded in a resolved configuration.

        ``fraction`` is always a float, so the mapping round-trips through the
        configuration identity hash exactly as the validated selection does.
        """
        return {"mode": self.mode, "fraction": self.fraction, "seed": self.seed}


def select_instances(
    instances: Sequence[T], selection: DatasetSelection
) -> tuple[T, ...]:
    """Return the deterministic subset declared by ``selection``."""
    if selection.mode not in BUILTIN_STRATEGIES or selection.mode in _registered:
        instances = tuple(instances)
    if len(instances) == 0:
        raise ValueError("cannot select from an empty instance list")
    return tuple(
        selection_strategy(selection.mode)(
            instances, selection.fraction, selection.seed
        )
    )


def incremental_schedule(
    instances: Sequence[T], factors: Sequence[float], seed: int = 0
) -> tuple[tuple[float, tuple[T, ...]], ...]:
    """Return nested subsets for a growing-factor training schedule."""
    return _schedule(instances, factors, seed, "incremental")


def generation_batch(
    instances: Sequence[T],
    selection: DatasetSelection,
    generation: int,
    *,
    rotate: bool = False,
) -> tuple[T, ...]:
    """Mini-batch for one generation; ``rotate`` changes it every generation.

    With ``rotate = False`` the batch is fixed for the whole run (the
    historical behaviour). With ``rotate = True`` the seed is derived from the
    run seed and the generation index, so the batch is random per generation
    but still reproducible when the run is resumed.
    """
    if type(generation) is not int or generation < 0:
        raise ValueError("generation must be a non-negative integer")
    if type(rotate) is not bool:
        raise ValueError("rotate must be a boolean")
    if not rotate or selection.mode == "all":
        return select_instances(instances, selection)
    rotated = DatasetSelection(
        selection.mode, selection.fraction, selection.seed + generation
    )
    return select_instances(instances, rotated)


def decremental_schedule(
    instances: Sequence[T], factors: Sequence[float], seed: int = 0
) -> tuple[tuple[float, tuple[T, ...]], ...]:
    """Return nested subsets for a shrinking-factor training schedule."""
    return _schedule(instances, factors, seed, "decremental")


def _schedule(
    instances: Sequence[T],
    factors: Sequence[float],
    seed: int,
    mode: str,
) -> tuple[tuple[float, tuple[T, ...]], ...]:
    values = tuple(instances)
    return tuple(
        (
            float(factor),
            select_instances(values, DatasetSelection(mode, float(factor), seed)),
        )
        for factor in factors
    )
