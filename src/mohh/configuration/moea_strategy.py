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
    block_generations: int = 100

    def __post_init__(self) -> None:
        if self.name not in {"rotating_moea_robust", "random_moea_blocks_robust"}:
            raise ValueError("unsupported MOEA strategy")
        if len(self.cycle) < 2:
            raise ValueError("rotating_moea_robust requires at least two MOEAs")
        if len({item.name for item in self.cycle}) != len(self.cycle):
            raise ValueError("MOEA strategy cycle cannot contain duplicates")
        if type(self.block_generations) is not int or self.block_generations < 1:
            raise ValueError("strategy block generations must be positive")
        for moea in self.cycle:
            validate_search_moea(moea)
        if self.name == "random_moea_blocks_robust":
            # The default configuration uses MOEA/D, NSGA-III and AGE-MOEA2;
            # other registered MOEAs may be supplied for controlled experiments.
            if len(self.cycle) < 2:
                raise ValueError("random block strategy needs at least two MOEAs")

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "MoeaStrategyConfig":
        if set(value) - {"name", "cycle", "block_generations"}:
            raise ValueError("MOEA strategy fields are invalid")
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
        return cls(
            value["name"],
            tuple(components),
            value.get("block_generations", 100),
        )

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
            "block_generations": self.block_generations,
        }
