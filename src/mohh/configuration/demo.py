"""Validated configuration for the small synthetic classical prototype."""

from dataclasses import asdict, dataclass
from typing import Any

from mohh.configuration.models import (
    BudgetConfig,
    ComponentConfig,
    ExecutionConfig,
    ExperimentConfig,
)
from mohh.operators.permutation import available_operators

__all__ = [
    "BudgetConfig",
    "ComponentConfig",
    "DemoConfig",
    "ExecutionConfig",
    "ExperimentConfig",
]


@dataclass(frozen=True)
class DemoConfig:
    operator: str = "cx"
    seed: int = 42
    generations: int = 3
    partitions: int = 3
    neighbors: int = 2

    def __post_init__(self) -> None:
        if (
            not isinstance(self.operator, str)
            or self.operator not in available_operators()
        ):
            raise ValueError(f"operator must be one of {available_operators()}")
        for name in ("seed", "generations", "partitions", "neighbors"):
            if type(getattr(self, name)) is not int:
                raise ValueError(f"{name} must be an integer")
        if not 0 <= self.seed <= 2**32 - 1:
            raise ValueError("seed must be between 0 and 2**32 - 1")
        if not 1 <= self.generations <= 50 or not 1 <= self.partitions <= 49:
            raise ValueError("prototype generations/partitions are out of range")
        if not 2 <= self.neighbors <= self.partitions + 1:
            raise ValueError("neighbors must be between 2 and the population size")

    @classmethod
    def from_mapping(cls, values: dict[str, Any]) -> "DemoConfig":
        allowed = {"operator", "seed", "generations", "partitions", "neighbors"}
        if set(values) - allowed:
            raise ValueError(
                f"unknown fields: {', '.join(sorted(set(values) - allowed))}"
            )
        return cls(**values)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
