"""LLM generation composition for configured LLaMEA experiments."""

from __future__ import annotations

from collections.abc import Callable, Mapping

from mohh.configuration.llamea import LLaMEAExperimentConfig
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
from mohh.search.llamea.prompt_templates import render_template, resolve_template
from mohh.search.llamea.provider import LlmProposalGenerator

ProviderFactories = Mapping[str, ProviderFactory]
PromptRenderer = Callable[[object | None], str]
FeedbackRenderer = Callable[[object | None, FeedbackArtifact], str]
FeedbackFactory = Callable[[PermutationSourceArtifact, float, int], FeedbackArtifact]


def build_provider_factories(
    config: LlmGenerationConfig,
    injected: ProviderFactories | None,
) -> dict[str, ProviderFactory]:
    """Resolve provider factories from the central registry.

    Built-ins live in :mod:`mohh.infrastructure.provider_registry`;
    ``MOHH_PROVIDER_MODULES`` extensions and explicit ``injected`` overrides
    are applied on top. Adding a provider is one registry entry there.
    """
    from mohh.infrastructure.provider_registry import provider_factories

    factories = provider_factories(injected)
    if not callable(factories.get(config.provider)):
        available = ", ".join(sorted(factories)) or "none"
        raise ValueError(
            f"unknown LLM provider {config.provider!r}; available: {available}"
        )
    return factories


def build_configured_generator(
    config: LLaMEAExperimentConfig,
    providers: ProviderFactories,
    *,
    generation_config: LlmGenerationConfig | None = None,
    prior_sources: tuple[PermutationSourceArtifact, ...] = (),
    parse: Callable[[str], PermutationSourceArtifact] = (
        PermutationSourceArtifact.create
    ),
    describe: Callable[[object], str | tuple[str, str]] | None = None,
) -> LlmProposalGenerator:
    """Compose configured provider, prompt renderers, and source parser."""
    template = resolve_template(config.search.prompt_template)

    def render(candidate: object | None) -> str:
        return template.render(candidate, None)

    return build_proposal_generator(
        generation_config or config.generation,
        providers,
        render,
        parse,
        lambda candidate, feedback: render_with_feedback(render, candidate, feedback),
        config.search.operator_memory,
        prior_sources=prior_sources,
        iterations=config.search.iterations,
        describe=describe,
        variation_prompts=config.search.variation_prompts,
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
