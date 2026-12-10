"""Reproducible instance selection for every generator that consumes datasets.

A generator declares an ordered list of instances. ``select_instances``
returns a deterministic subset of it according to:

- ``all``: every instance (the default, 100% of the dataset).
- ``random``: a mini-batch of ``round(fraction * N)`` instances drawn with a
  fixed seed.
- ``incremental``: nested prefixes of ``round(factor * N)`` instances for a
  growing training schedule (e.g. 0.1, 0.25, 0.5, 0.75, 1.0).

The selection is deterministic for a given (mode, fraction, seed, instances),
so it can be recorded in a resolved configuration and reproduced exactly.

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

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TypeVar

import numpy as np

T = TypeVar("T")

SELECTION_MODES = ("all", "random", "incremental")


@dataclass(frozen=True)
class DatasetSelection:
    """Declared subset policy recorded in a resolved configuration."""

    mode: str = "all"
    fraction: float = 1.0
    seed: int = 0

    def __post_init__(self) -> None:
        if self.mode not in SELECTION_MODES:
            raise ValueError(f"selection mode must be one of {SELECTION_MODES}")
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
        return {"mode": self.mode, "fraction": self.fraction, "seed": self.seed}


def select_instances(
    instances: Sequence[T], selection: DatasetSelection
) -> tuple[T, ...]:
    """Return the deterministic subset declared by ``selection``."""
    values = tuple(instances)
    if not values:
        raise ValueError("cannot select from an empty instance list")
    count = len(values)
    if selection.mode == "all" or selection.fraction == 1.0:
        return values
    size = min(count, max(1, round(selection.fraction * count)))
    if selection.mode == "incremental":
        return values[:size]
    indices = np.random.default_rng(selection.seed).choice(
        count, size=size, replace=False
    )
    return tuple(values[int(index)] for index in sorted(indices))


def incremental_schedule(
    instances: Sequence[T], factors: Sequence[float], seed: int = 0
) -> tuple[tuple[float, tuple[T, ...]], ...]:
    """Return nested subsets for a growing-factor training schedule."""
    values = tuple(instances)
    schedule = []
    for factor in factors:
        selection = DatasetSelection("incremental", float(factor), seed)
        schedule.append((float(factor), select_instances(values, selection)))
    return tuple(schedule)
