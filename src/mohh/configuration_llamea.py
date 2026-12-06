"""Validated configuration for a reproducible LLaMEA experiment."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from math import isfinite
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal

from mohh.configuration_models import ComponentConfig
from mohh.infrastructure.sandbox import SandboxPolicy
from mohh.search.llamea.generation_config import LlmGenerationConfig
from mohh.search.llamea.models import LLaMEAConfig

FeedbackPolicy = Literal["disabled", "ranking"]
DatasetSplit = Literal["train", "synthetic"]
_SCHEMA = "llamea-experiment-1"
_MAX_INITIAL_SOURCE_BYTES = 1_048_576


@dataclass(frozen=True)
class LLaMEAInstanceConfig:
    """Registered problem instance reference in the training split."""

    instance_id: str
    problem: ComponentConfig


@dataclass(frozen=True)
class LLaMEAExperimentConfig:
    """Resolved search, provider, training, and sandbox settings."""

    search: LLaMEAConfig
    generation: LlmGenerationConfig
    instances: tuple[LLaMEAInstanceConfig, ...]
    moea: ComponentConfig
    context_id: str
    initial_source_path: str
    dataset_split: DatasetSplit = "train"
    seed: int = 42
    feedback_policy: FeedbackPolicy = "disabled"
    sandbox: SandboxPolicy = SandboxPolicy()
    strong_priors: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.search, LLaMEAConfig):
            raise ValueError("LLaMEA search settings are required")
        if not isinstance(self.generation, LlmGenerationConfig):
            raise ValueError("LLM generation settings are required")
        _validate_instances(self.instances)
        _validate_execution(self.moea, self.context_id, self.dataset_split, self.seed)
        _validate_policies(self.feedback_policy, self.sandbox)
        _validate_ledger_filename(self.generation.ledger_path)
        _validate_relative_source_path(self.initial_source_path)
        _validate_strong_priors(self.strong_priors, self.initial_source_path)

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> LLaMEAExperimentConfig:
        """Parse a strict JSON object and reject unsupported settings."""
        expected = {
            "schema_version",
            "search",
            "generation",
            "instances",
            "moea",
            "evaluation",
            "initial_source",
            "seed",
            "feedback",
            "sandbox",
        }
        if not isinstance(value, Mapping):
            raise ValueError("LLaMEA experiment configuration must be an object")
        if (
            set(value) not in (expected, expected | {"strong_priors"})
            or value.get("schema_version") != _SCHEMA
        ):
            raise ValueError("LLaMEA experiment configuration schema is invalid")
        try:
            search = _build_search(value["search"])
            generation = _build_generation(value["generation"])
            instances = _build_instances(value["instances"])
            moea = _build_component(value["moea"], "moea")
            evaluation = _mapping(value["evaluation"], "evaluation")
            _require_keys(evaluation, {"context_id", "dataset_split"}, "evaluation")
            feedback = _mapping(value["feedback"], "feedback")
            _require_keys(feedback, {"policy"}, "feedback")
            sandbox = _build_sandbox(value["sandbox"])
            return cls(
                search=search,
                generation=generation,
                instances=instances,
                moea=moea,
                context_id=evaluation["context_id"],
                initial_source_path=value["initial_source"],
                dataset_split=evaluation["dataset_split"],
                seed=value["seed"],
                feedback_policy=feedback["policy"],
                sandbox=sandbox,
                strong_priors=_build_strong_priors(value.get("strong_priors", [])),
            )
        except TypeError as error:
            raise ValueError(
                "LLaMEA experiment configuration values are invalid"
            ) from error

    def read_initial_source(self, configuration_directory: Path) -> bytes:
        """Read the initial operator source without allowing path traversal."""
        return _read_source_file(
            self.initial_source_path, configuration_directory, "initial operator"
        )

    def read_strong_prior_sources(
        self, configuration_directory: Path
    ) -> tuple[bytes, ...]:
        """Read optional prior sources under the configuration directory."""
        return tuple(
            _read_source_file(path, configuration_directory, "strong prior")
            for path in self.strong_priors
        )

    def to_mapping(self) -> dict[str, Any]:
        """Return the serializable resolved configuration."""
        return {
            "schema_version": _SCHEMA,
            "search": asdict(self.search),
            "generation": self.generation.to_mapping(),
            "instances": [
                {
                    "id": item.instance_id,
                    "problem": _component_mapping(item.problem),
                }
                for item in self.instances
            ],
            "moea": _component_mapping(self.moea),
            "evaluation": {
                "context_id": self.context_id,
                "dataset_split": self.dataset_split,
            },
            "initial_source": self.initial_source_path,
            "strong_priors": list(self.strong_priors),
            "seed": self.seed,
            "feedback": {"policy": self.feedback_policy},
            "sandbox": {
                "max_seconds": self.sandbox.max_seconds,
                "max_output_bytes": self.sandbox.max_output_bytes,
                "max_memory_bytes": self.sandbox.max_memory_bytes,
            },
        }


def _read_source_file(
    relative_path: str, configuration_directory: Path, label: str
) -> bytes:
    root = configuration_directory.resolve()
    source = (root / relative_path).resolve()
    if not source.is_relative_to(root):
        raise ValueError(f"{label} path escapes the configuration directory")
    if not source.is_file():
        raise ValueError(f"{label} source must be a regular file")
    if source.stat().st_size > _MAX_INITIAL_SOURCE_BYTES:
        raise ValueError(f"{label} source exceeds the 1 MiB limit")
    content = source.read_bytes()
    if not content.strip():
        raise ValueError(f"{label} source must not be empty")
    return content


def load_llamea_experiment_config(
    path: Path,
) -> tuple[LLaMEAExperimentConfig, Path]:
    """Load a strict JSON configuration and return its source directory."""
    try:
        value = json.loads(
            path.read_text(encoding="utf-8"),
            parse_constant=_reject_nonstandard_json_constant,
            object_pairs_hook=_reject_duplicate_json_keys,
        )
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read LLaMEA configuration: {path}") from error
    return LLaMEAExperimentConfig.from_mapping(value), path.resolve().parent


def _build_search(value: object) -> LLaMEAConfig:
    settings = _mapping(value, "search")
    _require_keys(
        settings, {"iterations", "accept_equal", "generation_retries"}, "search"
    )
    return LLaMEAConfig(**settings)


def _build_generation(value: object) -> LlmGenerationConfig:
    return LlmGenerationConfig.from_mapping(dict(_mapping(value, "generation")))


def _build_instances(value: object) -> tuple[LLaMEAInstanceConfig, ...]:
    if not isinstance(value, list) or not value:
        raise ValueError("instances must be a nonempty array")
    instances: list[LLaMEAInstanceConfig] = []
    for entry in value:
        item = _mapping(entry, "instance")
        _require_keys(item, {"id", "problem"}, "instance")
        instances.append(
            LLaMEAInstanceConfig(
                _required_text(item["id"], "instance id"),
                _build_component(item["problem"], "problem"),
            )
        )
    return tuple(instances)


def _build_strong_priors(value: object) -> tuple[str, ...]:
    if not isinstance(value, list):
        raise ValueError("strong priors must be an array of source paths")
    return tuple(_required_text(item, "strong prior path") for item in value)


def _build_component(value: object, label: str) -> ComponentConfig:
    item = _mapping(value, label)
    unknown = set(item) - {"name", "parameters"}
    if unknown:
        raise ValueError(
            f"{label} has unknown configuration fields: {', '.join(sorted(unknown))}"
        )
    if "name" not in item:
        raise ValueError(f"{label} name is required")
    parameters = item.get("parameters", {})
    if not isinstance(parameters, Mapping):
        raise ValueError(f"{label} parameters must be an object")
    frozen = _freeze_json(parameters, f"{label} parameters")
    return ComponentConfig(_required_text(item["name"], f"{label} name"), frozen)


def _build_sandbox(value: object) -> SandboxPolicy:
    settings = dict(_mapping(value, "sandbox"))
    if "network" in settings and settings["network"] is not False:
        raise ValueError("LLaMEA sandbox network access must remain disabled")
    settings.pop("network", None)
    _require_keys(
        settings,
        {"max_seconds", "max_output_bytes", "max_memory_bytes"},
        "sandbox",
    )
    return SandboxPolicy(
        max_seconds=settings["max_seconds"],
        max_output_bytes=settings["max_output_bytes"],
        max_memory_bytes=settings["max_memory_bytes"],
    )


def _validate_relative_source_path(value: str, label: str = "initial source") -> None:
    if (
        not isinstance(value, str)
        or not value.strip()
        or Path(value).is_absolute()
        or ".." in Path(value).parts
    ):
        raise ValueError(f"{label} must be a safe relative path")


def _validate_strong_priors(paths: tuple[str, ...], initial_source_path: str) -> None:
    if not isinstance(paths, tuple) or any(not isinstance(path, str) for path in paths):
        raise ValueError("strong priors must be an immutable tuple")
    if len(set(paths)) != len(paths) or initial_source_path in paths:
        raise ValueError("strong prior source paths must be unique")
    for path in paths:
        _validate_relative_source_path(path, "strong prior")


def _validate_ledger_filename(value: str | None) -> None:
    if value is None:
        return
    path = Path(value)
    if path.is_absolute() or len(path.parts) != 1 or path.name in {"", ".", ".."}:
        raise ValueError("LLM ledger path must be a filename stored in this run")


def _validate_instances(instances: tuple[LLaMEAInstanceConfig, ...]) -> None:
    if not instances or any(
        not isinstance(item, LLaMEAInstanceConfig) for item in instances
    ):
        raise ValueError("at least one configured training instance is required")
    ids = tuple(item.instance_id for item in instances)
    if any(not isinstance(value, str) or not value.strip() for value in ids) or len(
        set(ids)
    ) != len(ids):
        raise ValueError("training instance identities must be unique and nonempty")
    if any(not isinstance(item.problem, ComponentConfig) for item in instances):
        raise ValueError("training instances require registered problem components")


def _validate_execution(
    moea: ComponentConfig, context_id: str, dataset_split: str, seed: int
) -> None:
    if not isinstance(moea, ComponentConfig):
        raise ValueError("MOEA component is required")
    if not isinstance(context_id, str) or not context_id.strip():
        raise ValueError("evaluation context identity is required")
    if dataset_split not in ("train", "synthetic"):
        raise ValueError("LLaMEA may only consume train or synthetic instances")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("seed must be between zero and 2**32 - 1")


def _validate_policies(policy: str, sandbox: SandboxPolicy) -> None:
    if policy not in ("disabled", "ranking"):
        raise ValueError("feedback policy must be disabled or ranking")
    if not isinstance(sandbox, SandboxPolicy):
        raise ValueError("sandbox policy is required")


def _component_mapping(component: ComponentConfig) -> dict[str, Any]:
    return {
        "name": component.name,
        "parameters": _thaw_json(component.parameters or {}),
    }


def _mapping(value: object, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} configuration must be an object")
    return value


def _require_keys(value: Mapping[str, Any], expected: set[str], label: str) -> None:
    missing = expected - set(value)
    unknown = set(value) - expected
    if missing or unknown:
        details = []
        if missing:
            details.append(f"missing: {', '.join(sorted(missing))}")
        if unknown:
            details.append(f"unknown: {', '.join(sorted(unknown))}")
        message = "; ".join(details)
        raise ValueError(f"{label} configuration fields are invalid ({message})")


def _required_text(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be nonempty text")
    return value


def _reject_nonstandard_json_constant(value: str) -> None:
    raise ValueError(f"non-standard JSON number is not allowed: {value}")


def _reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate key in LLaMEA configuration: {key}")
        result[key] = value
    return result


def _freeze_json(value: Any, label: str) -> Any:
    """Validate JSON-compatible parameters and freeze nested containers."""
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not isfinite(value):
            raise ValueError(f"{label} must not contain non-finite numbers")
        return value
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise ValueError(f"{label} object keys must be strings")
        return MappingProxyType(
            {key: _freeze_json(item, label) for key, item in value.items()}
        )
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_json(item, label) for item in value)
    raise ValueError(f"{label} must contain only JSON-compatible values")


def _thaw_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _thaw_json(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw_json(item) for item in value]
    return value
