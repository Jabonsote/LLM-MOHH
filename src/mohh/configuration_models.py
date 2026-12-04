"""Composable experiment configuration models."""

from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Mapping


@dataclass(frozen=True)
class ComponentConfig:
    name: str
    parameters: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("component name is required")
        if self.parameters is not None and not isinstance(self.parameters, Mapping):
            raise ValueError("component parameters must be a mapping")
        object.__setattr__(
            self, "parameters", MappingProxyType(dict(self.parameters or {}))
        )


@dataclass(frozen=True)
class BudgetConfig:
    unit: str = "generations"
    value: int = 1

    def __post_init__(self) -> None:
        if self.unit not in {"generations", "evaluations", "queries", "seconds"}:
            raise ValueError("unsupported budget unit")
        if type(self.value) is not int or self.value < 1:
            raise ValueError("budget value must be positive")


@dataclass(frozen=True)
class ExecutionConfig:
    backend: str = "local"
    workers: int = 1

    def __post_init__(self) -> None:
        if (
            not isinstance(self.backend, str)
            or not self.backend
            or type(self.workers) is not int
            or self.workers < 1
        ):
            raise ValueError("execution backend and workers must be valid")


@dataclass(frozen=True)
class ExperimentConfig:
    problem: ComponentConfig
    operator: ComponentConfig
    moea: ComponentConfig
    budget: BudgetConfig = BudgetConfig()
    execution: ExecutionConfig = ExecutionConfig()
    seed: int = 42

    def __post_init__(self) -> None:
        if type(self.seed) is not int or not 0 <= self.seed <= 2**32 - 1:
            raise ValueError("seed must be between 0 and 2**32 - 1")

    @classmethod
    def from_mapping(cls, values: dict[str, Any]) -> "ExperimentConfig":
        required = {"problem", "operator", "moea"}
        missing = required - set(values)
        if missing:
            raise ValueError(
                f"missing configuration fields: {', '.join(sorted(missing))}"
            )
        unknown = set(values) - required - {"budget", "execution", "seed"}
        if unknown:
            raise ValueError(
                f"unknown configuration fields: {', '.join(sorted(unknown))}"
            )
        components = [
            ComponentConfig(**values[name]) for name in ("problem", "operator", "moea")
        ]
        return cls(
            components[0],
            components[1],
            components[2],
            budget=BudgetConfig(**values.get("budget", {})),
            execution=ExecutionConfig(**values.get("execution", {})),
            seed=values.get("seed", 42),
        )
