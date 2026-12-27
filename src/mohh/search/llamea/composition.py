"""Explicit composition of configured LLM providers and proposal parsing."""

import os
from collections.abc import Callable, Mapping
from typing import TypeVar

from mohh.infrastructure.llm_contracts import LlmProvider
from mohh.infrastructure.llm_ledger import JsonlLlmLedger
from mohh.infrastructure.llm_recording import DurableRecordingProvider
from mohh.search.llamea.feedback import FeedbackArtifact
from mohh.search.llamea.generation_config import LlmGenerationConfig
from mohh.search.llamea.provider import LlmProposalGenerator

Candidate = TypeVar("Candidate")
ProviderFactory = Callable[[LlmGenerationConfig], LlmProvider]


def build_proposal_generator(
    config: LlmGenerationConfig,
    providers: Mapping[str, ProviderFactory],
    render: Callable[[object], str],
    parse: Callable[[str], Candidate],
    render_feedback: Callable[[object, FeedbackArtifact], str] | None = None,
    memory_capacity: int = 0,
    prior_sources: tuple[object, ...] = (),
    iterations: int = 1,
    describe: Callable[[object], str | tuple[str, str]] | None = None,
    variation_prompts: str = "baseline",
) -> LlmProposalGenerator:
    """Resolve one injected provider factory and build its configured adapter."""
    factory = providers.get(config.provider)
    if factory is None:
        available = ", ".join(sorted(providers)) or "none"
        raise ValueError(
            f"unknown LLM provider {config.provider!r}; available: {available}"
        )
    provider = factory(config)
    if config.ledger_path is not None:
        provider = DurableRecordingProvider(
            provider, JsonlLlmLedger(config.ledger_path)
        )
    window = config.context_window
    if config.provider == "vllm" and os.getenv("MOHH_VLLM_CONTEXT"):
        server_limit = int(os.environ["MOHH_VLLM_CONTEXT"])
        window = min(window or server_limit, server_limit)
    return LlmProposalGenerator(
        provider,
        config.model,
        render,
        parse,
        max_requests=config.max_requests,
        configuration_id=config.identity,
        parameters=config.parameters,
        render_feedback=render_feedback,
        memory_capacity=memory_capacity,
        prior_sources=prior_sources,
        temperature_end=config.temperature_end,
        context_window=window,
        iterations=iterations,
        describe=describe,
        variation_prompts=variation_prompts,
    )
