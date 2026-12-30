"""Extensible outer-search MOEA strategies."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from mohh.configuration.models import ComponentConfig
from mohh.configuration.search_moea_profile import (
    normalize_search_moea,
    validate_search_moea,
)


@dataclass(frozen=True)
class MoeaStrategyConfig:
    """A named strategy and its cyclic inner-MOEA components."""

    name: str
    cycle: tuple[ComponentConfig, ...]

    def __post_init__(self) -> None:
        if self.name != "rotating_moea_robust":
            raise ValueError("unsupported MOEA strategy")
        if len(self.cycle) < 2:
            raise ValueError("rotating_moea_robust requires at least two MOEAs")
        if len({item.name for item in self.cycle}) != len(self.cycle):
            raise ValueError("MOEA strategy cycle cannot contain duplicates")
        for moea in self.cycle:
            validate_search_moea(moea)

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "MoeaStrategyConfig":
        if set(value) != {"name", "cycle"}:
            raise ValueError("MOEA strategy requires only name and cycle")
        cycle = value["cycle"]
        if not isinstance(cycle, list):
            raise ValueError("MOEA strategy cycle must be a list")
        components = []
        for item in cycle:
            if not isinstance(item, Mapping) or set(item) - {"name", "parameters"}:
                raise ValueError("each strategy MOEA must be a component")
            if "name" not in item:
                raise ValueError("each strategy MOEA requires a name")
            components.append(
                normalize_search_moea(
                    ComponentConfig(item["name"], item.get("parameters", {}))
                )
            )
        return cls(value["name"], tuple(components))

    def for_generation(self, generation: int) -> ComponentConfig:
        if type(generation) is not int or generation < 0:
            raise ValueError("generation must be a non-negative integer")
        return self.cycle[generation % len(self.cycle)]

    def to_mapping(self) -> dict[str, object]:
        return {
            "name": self.name,
            "cycle": [
                {"name": item.name, "parameters": dict(item.parameters or {})}
                for item in self.cycle
            ],
        }
