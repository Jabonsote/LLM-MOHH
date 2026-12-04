"""Small immutable registry for explicitly selected auxiliary indicators."""

from collections.abc import Callable, Mapping
from types import MappingProxyType

import numpy as np
from numpy.typing import NDArray

Indicator = Callable[[NDArray[np.float64], NDArray[np.float64]], float]


class IndicatorRegistry:
    """Immutable registry that rejects duplicate and unknown indicators."""

    def __init__(self, values: Mapping[str, Indicator] | None = None) -> None:
        self._values = MappingProxyType(dict(values or {}))

    def register(self, name: str, indicator: Indicator) -> "IndicatorRegistry":
        if not name:
            raise ValueError("indicator name is required")
        if name in self._values:
            raise ValueError(f"indicator already registered: {name}")
        if not callable(indicator):
            raise TypeError("indicator must be callable")
        values = dict(self._values)
        values[name] = indicator
        return IndicatorRegistry(values)

    def names(self) -> tuple[str, ...]:
        return tuple(self._values)

    def resolve(self, name: str) -> Indicator:
        try:
            return self._values[name]
        except KeyError as error:
            raise ValueError(
                f"unknown indicator {name!r}; available: {self.names()}"
            ) from error
