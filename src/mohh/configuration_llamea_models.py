"""Validated dataclasses for a reproducible LLaMEA experiment."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

from mohh.configuration_llamea_json import mapping as _mapping
from mohh.configuration_llamea_json import require_keys as _require_keys
from mohh.configuration_llamea_json import required_text as _required_text
from mohh.configuration_llamea_parsing import build_component as _build_component
from mohh.configuration_llamea_parsing import build_generation as _build_generation
from mohh.configuration_llamea_parsing import build_sandbox as _build_sandbox
from mohh.configuration_llamea_parsing import build_search as _build_search
from mohh.configuration_llamea_parsing import (
    build_strong_priors as _build_strong_priors,
)
from mohh.configuration_llamea_parsing import (
    component_mapping as _component_mapping,
)
from mohh.configuration_llamea_validation import (
    validate_execution as _validate_execution,
)
from mohh.configuration_llamea_validation import (
    validate_ledger_filename as _validate_ledger_filename,
)
from mohh.configuration_llamea_validation import (
    validate_moea_exercises_operator as _validate_moea_exercises_operator,
)
from mohh.configuration_llamea_validation import (
    validate_policies as _validate_policies,
)
from mohh.configuration_llamea_validation import (
    validate_relative_source_path as _validate_relative_source_path,
)
from mohh.configuration_llamea_validation import (
    validate_strong_priors as _validate_strong_priors,
)
from mohh.configuration_models import ComponentConfig
from mohh.infrastructure.sandbox import SandboxPolicy
from mohh.search.llamea.generation_config import LlmGenerationConfig
from mohh.search.llamea.models import LLaMEAConfig

FeedbackPolicy = Literal["disabled", "ranking"]
DatasetSplit = Literal["train", "synthetic"]
SCHEMA = "llamea-experiment-1"
MAX_INITIAL_SOURCE_BYTES = 1_048_576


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
        _validate_moea_exercises_operator(self.moea)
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
            or value.get("schema_version") != SCHEMA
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
            "schema_version": SCHEMA,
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
    if source.stat().st_size > MAX_INITIAL_SOURCE_BYTES:
        raise ValueError(f"{label} source exceeds the 1 MiB limit")
    content = source.read_bytes()
    if not content.strip():
        raise ValueError(f"{label} source must not be empty")
    return content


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
