"""Composable experiment configuration models."""

from collections.abc import Mapping as MappingABC
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Mapping


@dataclass(frozen=True)
class ComponentConfig:
    name: str
    parameters: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("component name is required")
        if self.parameters is not None and not isinstance(self.parameters, Mapping):
            raise ValueError("component parameters must be a mapping")
        if self.parameters is not None and any(
            not isinstance(key, str) or not key.strip() for key in self.parameters
        ):
            raise ValueError("component parameter names must be nonempty strings")
        object.__setattr__(
            self, "parameters", MappingProxyType(dict(self.parameters or {}))
        )


@dataclass(frozen=True)
class BudgetConfig:
    unit: str = "generations"
    value: int = 1

    def __post_init__(self) -> None:
        if not isinstance(self.unit, str):
            raise ValueError("budget unit must be a string")
        if self.unit not in {"generations", "evaluations", "queries", "seconds"}:
            raise ValueError("unsupported budget unit")
        if type(self.value) is not int or self.value < 1:
            raise ValueError("budget value must be positive")


@dataclass(frozen=True)
class ExecutionConfig:
    backend: str = "local"
    workers: int = 0

    def __post_init__(self) -> None:
        if (
            not isinstance(self.backend, str)
            or not self.backend.strip()
            or type(self.workers) is not int
            or self.workers < 0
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
        if not isinstance(values, MappingABC):
            raise ValueError("experiment configuration must be a mapping")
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
        try:
            components = [
                ComponentConfig(**_component_values(values[name], name))
                for name in ("problem", "operator", "moea")
            ]
            budget = BudgetConfig(**_optional_mapping(values, "budget"))
            execution = ExecutionConfig(**_optional_mapping(values, "execution"))
            return cls(
                components[0],
                components[1],
                components[2],
                budget=budget,
                execution=execution,
                seed=values.get("seed", 42),
            )
        except TypeError as error:
            raise ValueError("experiment configuration values are invalid") from error


def _component_values(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, MappingABC):
        raise ValueError(f"{name} configuration must be a mapping")
    return dict(value)


def _optional_mapping(values: MappingABC[str, Any], name: str) -> dict[str, Any]:
    value = values.get(name, {})
    if not isinstance(value, MappingABC):
        raise ValueError(f"{name} configuration must be a mapping")
    return dict(value)
