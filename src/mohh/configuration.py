"""Validated configuration for the small synthetic classical prototype."""

from dataclasses import asdict, dataclass
from typing import Any

from mohh.operators.permutation import available_operators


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


@dataclass(frozen=True)
class ComponentConfig:
    """Named component plus a defensive parameter copy."""

    name: str
    parameters: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("component name is required")
        object.__setattr__(self, "parameters", dict(self.parameters or {}))


@dataclass(frozen=True)
class BudgetConfig:
    unit: str = "generations"
    value: int = 1

    def __post_init__(self) -> None:
        if self.unit not in {"generations", "evaluations", "queries", "seconds"}:
            raise ValueError("unsupported budget unit")
        if self.value < 1:
            raise ValueError("budget value must be positive")


@dataclass(frozen=True)
class ExecutionConfig:
    backend: str = "local"
    workers: int = 1

    def __post_init__(self) -> None:
        if not self.backend or self.workers < 1:
            raise ValueError("execution backend and workers must be valid")


@dataclass(frozen=True)
class ExperimentConfig:
    """Composable configuration resolved before scientific execution."""

    problem: ComponentConfig
    operator: ComponentConfig
    moea: ComponentConfig
    budget: BudgetConfig = BudgetConfig()
    execution: ExecutionConfig = ExecutionConfig()
    seed: int = 42

    def __post_init__(self) -> None:
        if not 0 <= self.seed <= 2**32 - 1:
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
