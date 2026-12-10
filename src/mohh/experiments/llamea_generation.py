"""LLM generation composition for configured LLaMEA experiments."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping

from mohh.configuration.llamea import LLaMEAExperimentConfig
from mohh.infrastructure.llm_ollama import OllamaProvider
from mohh.infrastructure.llm_openai_compatible import OpenAICompatibleProvider
from mohh.infrastructure.model_management import (
    auto_models_enabled,
    ensure_model,
    ensure_ollama_model,
    ensure_openai_server,
)
from mohh.infrastructure.permutation_source_artifact import (
    PermutationSourceArtifact,
)
from mohh.search.llamea.composition import (
    ProviderFactory,
    build_proposal_generator,
)
from mohh.search.llamea.evaluation import PermutationCohortEvaluator
from mohh.search.llamea.feedback import FeedbackArtifact, build_feedback
from mohh.search.llamea.generation_config import LlmGenerationConfig
from mohh.search.llamea.provider import LlmProposalGenerator

ProviderFactories = Mapping[str, ProviderFactory]
PromptRenderer = Callable[[object | None], str]
FeedbackRenderer = Callable[[object | None, FeedbackArtifact], str]
FeedbackFactory = Callable[[PermutationSourceArtifact, float, int], FeedbackArtifact]


def build_provider_factories(
    config: LlmGenerationConfig,
    injected: ProviderFactories | None,
) -> dict[str, ProviderFactory]:
    """Build default local/API adapters and apply explicit factory overrides."""
    factories: dict[str, ProviderFactory] = {
        "ollama": lambda settings: _ollama_provider(settings),
        "openai-compatible": lambda settings: _openai_provider(settings, "vllm"),
        "strata": lambda settings: _openai_provider(settings, "strata"),
        "vllm": lambda settings: _openai_provider(settings, "vllm"),
    }
    factories.update(injected or {})
    if not callable(factories.get(config.provider)):
        available = ", ".join(sorted(factories)) or "none"
        raise ValueError(
            f"unknown LLM provider {config.provider!r}; available: {available}"
        )
    return factories


def _ollama_provider(settings: LlmGenerationConfig) -> OllamaProvider:
    endpoint = settings.endpoint or "http://127.0.0.1:11434"
    if auto_models_enabled():
        ensure_ollama_model(settings.model, endpoint)
    return OllamaProvider(settings.model, endpoint)


def _openai_provider(
    settings: LlmGenerationConfig, server: str
) -> OpenAICompatibleProvider:
    default = (
        "http://127.0.0.1:8080/v1" if server == "strata" else "http://127.0.0.1:8000/v1"
    )
    endpoint = settings.endpoint or default
    if auto_models_enabled():
        model_path = ensure_model(settings.model)
        ensure_openai_server(endpoint, model_path, server)
    return OpenAICompatibleProvider(endpoint)


def build_configured_generator(
    config: LLaMEAExperimentConfig,
    providers: ProviderFactories,
    *,
    generation_config: LlmGenerationConfig | None = None,
) -> LlmProposalGenerator:
    """Compose configured provider, prompt renderers, and source parser."""
    return build_proposal_generator(
        generation_config or config.generation,
        providers,
        render_permutation_prompt,
        PermutationSourceArtifact.create,
        render_ranking_feedback,
        config.search.operator_memory,
    )


def render_permutation_prompt(candidate: object | None) -> str:
    """Render the crossover task with source only when refining an incumbent."""
    instruction = (
        "Implement Cycle Crossover (CX) for two equal-length permutation lists. "
        "Return only Python source defining exactly "
        "crossover(parent_a, parent_b, random_seed). Use only Python built-ins; "
        "do not import modules, mutate either parent, or seed global randomness. "
        "Both parents are lists of the integers 0..n-1, each appearing exactly "
        "once. Return a tuple of two lists, each containing every parent value "
        "exactly once (no None placeholders, no repeated or missing values). "
        "Build cycles by starting at the first unvisited index, then "
        "following the index of parent_b[index] in parent_a until the cycle "
        "closes. Alternate cycles between parents: even cycles copy parent_a "
        "into child 1 and parent_b into child 2; odd cycles do the reverse. "
        "random_seed is required by the signature but unused. Do not add a "
        "docstring, annotations, defaults, imports, examples, or top-level "
        "execution."
    )
    if candidate is None:
        return (
            f"{instruction} Generate a new implementation from scratch; no "
            "incumbent source is provided."
        )
    artifact = _as_artifact(candidate)
    return f"{instruction} Current operator source:\n{artifact.source}"


def render_ranking_feedback(
    candidate: object | None, feedback: FeedbackArtifact
) -> str:
    """Append a stable ranking snapshot to the candidate prompt."""
    prompt = render_permutation_prompt(candidate)
    payload = json.dumps(
        {"context_id": feedback.context_id, "scores": dict(feedback.values)},
        sort_keys=True,
        separators=(",", ":"),
    )
    return f"{prompt}\n\nRanking feedback (lower is better): {payload}"


def build_feedback_factory(
    config: LLaMEAExperimentConfig,
    evaluator: PermutationCohortEvaluator[PermutationSourceArtifact],
) -> FeedbackFactory:
    """Create the configured feedback policy bound to this evaluator context."""
    if config.feedback_policy == "disabled":
        return lambda _candidate, _score, _iteration: build_feedback("disabled")

    def ranking_feedback(
        _candidate: PermutationSourceArtifact,
        _score: float,
        _iteration: int,
    ) -> FeedbackArtifact:
        return build_feedback("ranking", evaluator.ranking_snapshot)

    return ranking_feedback


def _as_artifact(candidate: object) -> PermutationSourceArtifact:
    if not isinstance(candidate, PermutationSourceArtifact):
        raise TypeError("LLaMEA candidates must be permutation source artifacts")
    return candidate
