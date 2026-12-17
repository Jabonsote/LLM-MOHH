"""Validated dataclasses for a reproducible LLaMEA experiment."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

from mohh._llamea_experiment_parsing import (
    parse_experiment_fields,
    validate_experiment_fields,
)
from mohh.configuration.llamea_instances import (
    LLaMEAInstanceConfig as LLaMEAInstanceConfig,
)
from mohh.configuration.llamea_instances import _validate_instances
from mohh.configuration.llamea_parsing import (
    component_mapping as _component_mapping,
)
from mohh.configuration.llamea_sources import read_source_file
from mohh.configuration.llamea_validation import (
    validate_execution as _validate_execution,
)
from mohh.configuration.llamea_validation import (
    validate_ledger_filename as _validate_ledger_filename,
)
from mohh.configuration.llamea_validation import (
    validate_moea_exercises_operator as _validate_moea_exercises_operator,
)
from mohh.configuration.llamea_validation import (
    validate_policies as _validate_policies,
)
from mohh.configuration.llamea_validation import (
    validate_relative_source_path as _validate_relative_source_path,
)
from mohh.configuration.llamea_validation import (
    validate_strong_priors as _validate_strong_priors,
)
from mohh.configuration.models import ComponentConfig
from mohh.configuration.search_moea_profile import (
    is_canonical_search_moea,
)
from mohh.configuration.search_moea_profile import (
    is_smoke_profile as _is_smoke_profile,
)
from mohh.data.dataset_sampling import DatasetSelection, select_instances
from mohh.infrastructure.sandbox import SandboxPolicy
from mohh.search.llamea.evaluation_cache import EvaluationCacheConfig
from mohh.search.llamea.generation_config import LlmGenerationConfig
from mohh.search.llamea.models import LLaMEAConfig

FeedbackPolicy = Literal["disabled", "ranking"]
DatasetSplit = Literal["train", "synthetic"]
SCHEMA = "llamea-experiment-1"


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
    dataset_selection: DatasetSelection = DatasetSelection()
    evaluation_cache: EvaluationCacheConfig | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.search, LLaMEAConfig):
            raise ValueError("LLaMEA search settings are required")
        if not isinstance(self.generation, LlmGenerationConfig):
            raise ValueError("LLM generation settings are required")
        _validate_instances(self.instances)
        if not isinstance(self.dataset_selection, DatasetSelection):
            raise ValueError("dataset selection must be a DatasetSelection")
        if self.evaluation_cache is not None and not isinstance(
            self.evaluation_cache, EvaluationCacheConfig
        ):
            raise ValueError("evaluation cache must be an EvaluationCacheConfig")
        _validate_execution(self.moea, self.context_id, self.dataset_split, self.seed)
        _validate_moea_exercises_operator(self.moea)
        _validate_policies(self.feedback_policy, self.sandbox)
        _validate_ledger_filename(self.generation.ledger_path)
        _validate_relative_source_path(self.initial_source_path)
        _validate_strong_priors(self.strong_priors, self.initial_source_path)

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> LLaMEAExperimentConfig:
        """Parse a strict JSON object and reject unsupported settings."""
        validate_experiment_fields(value)
        try:
            config = cls(**parse_experiment_fields(value))
        except TypeError as error:
            raise ValueError(
                "LLaMEA experiment configuration values are invalid"
            ) from error
        object.__setattr__(config, "_smoke_profile", _is_smoke_profile(value))
        # Cluster replicas: MOHH_SEED overrides the config seed so each node
        # runs an independent replica (same design, different trajectory).
        override = os.environ.get("MOHH_SEED", "").strip()
        if override:
            try:
                seed = int(override)
            except ValueError as error:
                raise ValueError("MOHH_SEED must be an integer") from error
            object.__setattr__(config, "seed", seed)
        if not is_canonical_search_moea(config.moea) and not _is_smoke_profile(value):
            raise ValueError(
                "LLaMEA searches must use the canonical inner MOEA/D profile "
                "(population 105, generations 300, Riesz-energy, no mutation); "
                "see mohh.configuration.search_moea_profile"
            )
        return config

    def read_initial_source(self, configuration_directory: Path) -> bytes:
        """Read the initial operator source without allowing path traversal."""
        return read_source_file(
            self.initial_source_path, configuration_directory, "initial operator"
        )

    @property
    def selected_instances(self) -> tuple[LLaMEAInstanceConfig, ...]:
        """Instances after applying the declared dataset selection policy."""
        return select_instances(self.instances, self.dataset_selection)

    def read_strong_prior_sources(
        self, configuration_directory: Path
    ) -> tuple[bytes, ...]:
        """Read optional prior sources under the configuration directory."""
        return tuple(
            read_source_file(path, configuration_directory, "strong prior")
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
                "cache": {
                    "enabled": (
                        self.evaluation_cache.enabled
                        if self.evaluation_cache is not None
                        else False
                    ),
                    "directory": (
                        self.evaluation_cache.directory
                        if self.evaluation_cache is not None
                        else ".cache/llamea/evaluations"
                    ),
                },
            },
            "initial_source": self.initial_source_path,
            **({"profile": "smoke"} if getattr(self, "_smoke_profile", False) else {}),
            "strong_priors": list(self.strong_priors),
            "dataset": self.dataset_selection.to_mapping(),
            "seed": self.seed,
            "feedback": {"policy": self.feedback_policy},
            "sandbox": {
                "max_seconds": self.sandbox.max_seconds,
                "max_output_bytes": self.sandbox.max_output_bytes,
                "max_memory_bytes": self.sandbox.max_memory_bytes,
            },
        }
