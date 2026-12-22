"""Builders for the nested LLaMEA experiment configuration sections."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from mohh.configuration.llamea_json import (
    freeze_json,
    mapping,
    require_keys,
    required_text,
    thaw_json,
)
from mohh.configuration.models import ComponentConfig
from mohh.infrastructure.sandbox import SandboxPolicy
from mohh.search.llamea.evaluation_cache import EvaluationCacheConfig
from mohh.search.llamea.generation_config import LlmGenerationConfig
from mohh.search.llamea.models import LLaMEAConfig

OPTIONAL_SEARCH_KEYS = {
    "workers",
    "diversity",
    "family_targeting",
    "operator_memory",
    "patience",
    "prior_every",
    "exploration_decay",
    "novelty_threshold",
    "operator_ucb",
    "reference_in_ranking",
    "prompt_template",
    "variation_prompts",
    "prompt_rank_spread",
    "operator_policy",
    "prompt_history",
    "summary_every",
    "evaluation_retries",
}


def build_search(value: object) -> LLaMEAConfig:
    """Parse search settings into their dataclass."""
    settings = mapping(value, "search")
    required = {"iterations", "accept_equal", "generation_retries"}
    missing = required - set(settings)
    if missing:
        raise ValueError(
            f"search configuration is missing: {', '.join(sorted(missing))}"
        )
    unknown = set(settings) - required - OPTIONAL_SEARCH_KEYS
    if unknown:
        raise ValueError(
            f"search has unknown configuration fields: {', '.join(sorted(unknown))}"
        )
    values = {key: settings[key] for key in required}
    for key in OPTIONAL_SEARCH_KEYS:
        if key in settings:
            values[key] = settings[key]
    return LLaMEAConfig(**values)


def build_generation(value: object) -> LlmGenerationConfig:
    """Parse provider and generation settings."""
    return LlmGenerationConfig.from_mapping(dict(mapping(value, "generation")))


def build_strong_priors(value: object) -> tuple[str, ...]:
    """Parse optional strong-prior source paths."""
    if not isinstance(value, list):
        raise ValueError("strong priors must be an array of source paths")
    return tuple(required_text(item, "strong prior path") for item in value)


def build_component(value: object, label: str) -> ComponentConfig:
    """Parse a registered component with frozen JSON parameters."""
    item = mapping(value, label)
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
    frozen = freeze_json(parameters, f"{label} parameters")
    return ComponentConfig(required_text(item["name"], f"{label} name"), frozen)


def build_sandbox(value: object) -> SandboxPolicy:
    """Parse resource limits while forcing network access off."""
    settings = dict(mapping(value, "sandbox"))
    if "network" in settings and settings["network"] is not False:
        raise ValueError("LLaMEA sandbox network access must remain disabled")
    settings.pop("network", None)
    require_keys(
        settings,
        {"max_seconds", "max_output_bytes", "max_memory_bytes"},
        "sandbox",
    )
    return SandboxPolicy(
        max_seconds=settings["max_seconds"],
        max_output_bytes=settings["max_output_bytes"],
        max_memory_bytes=settings["max_memory_bytes"],
    )


def build_evaluation_cache(value: object) -> EvaluationCacheConfig:
    """Parse optional persistent evaluation-cache settings."""
    if value is None:
        return EvaluationCacheConfig()
    settings = dict(mapping(value, "evaluation.cache"))
    unknown = set(settings) - {"enabled", "directory"}
    if unknown:
        raise ValueError(
            "evaluation cache has unknown configuration fields: "
            + ", ".join(sorted(unknown))
        )
    return EvaluationCacheConfig(
        enabled=settings.get("enabled", True),
        directory=settings.get("directory", ".cache/llamea/evaluations"),
    )


def component_mapping(component: ComponentConfig) -> dict[str, Any]:
    """Serialize a component back to its resolved JSON shape."""
    return {
        "name": component.name,
        "parameters": thaw_json(component.parameters or {}),
    }
