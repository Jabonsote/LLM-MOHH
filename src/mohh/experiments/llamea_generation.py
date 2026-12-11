"""LLM generation composition for configured LLaMEA experiments."""

from __future__ import annotations

from collections.abc import Callable, Mapping

from mohh.configuration.llamea import LLaMEAExperimentConfig
from mohh.infrastructure.llm_commandcode import CommandCodeProvider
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
from mohh.search.llamea.prompt import render_with_feedback
from mohh.search.llamea.prompt_templates import render_template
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
        "commandcode": lambda settings: CommandCodeProvider(settings.model),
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
        lambda candidate: render_permutation_prompt(
            candidate, config.search.prompt_template
        ),
        PermutationSourceArtifact.create,
        lambda candidate, feedback: render_ranking_feedback(
            candidate, feedback, config.search.prompt_template
        ),
        config.search.operator_memory,
    )


def render_permutation_prompt(
    candidate: object | None, template: str | None = None
) -> str:
    """Render the selected prompt template (cluster by default)."""
    return render_template(candidate, name=template)


def render_ranking_feedback(
    candidate: object | None,
    feedback: FeedbackArtifact,
    template: str | None = None,
) -> str:
    """Append history, last error and the ranking snapshot to the prompt."""
    return render_with_feedback(
        lambda value: render_permutation_prompt(value, template),
        candidate,
        feedback,
    )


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
