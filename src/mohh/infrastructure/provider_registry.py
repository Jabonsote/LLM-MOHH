"""Registry of LLM provider factories, extensible by name and by module.

Adding a provider (local server, hosted API, CLI, ...) is one registration:

- Built-in: add one entry to ``BUILTIN_PROVIDERS`` mapping a config name to a
  factory ``Callable[[LlmGenerationConfig], LlmProvider]``.
- External: list a module in ``MOHH_PROVIDER_MODULES`` (``:``-separated). The
  module must expose ``register() -> Mapping[str, ProviderFactory]``; its
  entries extend/override the built-ins for that process.
- Per-run: pass ``provider_factories`` overrides to the experiment API, which
  win over both.

Every provider must implement the shared contract in
:mod:`mohh.infrastructure.llm_contracts` (``complete(request) -> LlmResponse``
plus ``request_records``/``attempt_records`` via
:class:`~mohh.infrastructure.llm_recording.RecordingProvider`). Recording,
ledgers, retries and parsing stay in the shared generator; a provider only
transports a prompt to a model and returns text, tokens and thinking.
"""

from __future__ import annotations

import importlib
import os
from collections.abc import Callable, Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mohh.infrastructure.llm_contracts import LlmProvider
    from mohh.search.llamea.generation_config import LlmGenerationConfig

ProviderFactory = Callable[["LlmGenerationConfig"], "LlmProvider"]

#: Default provider when a generation config omits ``provider``.
DEFAULT_PROVIDER = "vllm"


def _commandcode(settings: "LlmGenerationConfig") -> "LlmProvider":
    from mohh.infrastructure.llm_commandcode import CommandCodeProvider

    return CommandCodeProvider(settings.model)


def _ollama(settings: "LlmGenerationConfig") -> "LlmProvider":
    from mohh.infrastructure.llm_ollama import OllamaProvider
    from mohh.infrastructure.model_management import (
        auto_models_enabled,
        ensure_ollama_model,
    )

    endpoint = (
        settings.endpoint
        or os.environ.get("MOHH_OLLAMA_ENDPOINT", "").strip()
        or "http://127.0.0.1:11434"
    )
    if auto_models_enabled():
        ensure_ollama_model(settings.model, endpoint)
    return OllamaProvider(settings.model, endpoint)


def _openai_for(server: str) -> ProviderFactory:
    def factory(settings: "LlmGenerationConfig") -> "LlmProvider":
        from mohh.infrastructure.llm_openai_compatible import OpenAICompatibleProvider
        from mohh.infrastructure.model_management import (
            auto_models_enabled,
            ensure_model,
            ensure_openai_server,
        )

        default = (
            "http://127.0.0.1:8080/v1"
            if server == "strata"
            else "http://127.0.0.1:8000/v1"
        )
        endpoint = (
            settings.endpoint
            or os.environ.get("MOHH_OPENAI_ENDPOINT", "").strip()
            or default
        )
        if auto_models_enabled():
            model_path = ensure_model(settings.model)
            ensure_openai_server(endpoint, model_path, server)
        return OpenAICompatibleProvider(endpoint)

    return factory


_openai = _openai_for("vllm")
_strata = _openai_for("strata")


#: Built-in providers by config name. This is the single extension point.
BUILTIN_PROVIDERS: Mapping[str, ProviderFactory] = MappingProxyType(
    {
        "commandcode": _commandcode,
        "ollama": _ollama,
        "openai-compatible": _openai,
        "strata": _strata,
        "vllm": _openai,
    }
)


def provider_factories(
    injected: Mapping[str, ProviderFactory] | None = None,
) -> dict[str, ProviderFactory]:
    """Return built-ins extended by ``MOHH_PROVIDER_MODULES`` and overrides."""
    factories: dict[str, ProviderFactory] = dict(BUILTIN_PROVIDERS)
    for module_name in os.environ.get("MOHH_PROVIDER_MODULES", "").split(":"):
        name = module_name.strip()
        if not name:
            continue
        extension = importlib.import_module(name)
        register = getattr(extension, "register", None)
        if not callable(register):
            raise ValueError(f"provider module {name!r} must expose register()")
        entries = register()
        if not isinstance(entries, Mapping):
            raise ValueError(
                f"provider module {name!r} register() must return a mapping"
            )
        factories.update(entries)
    factories.update(injected or {})
    return factories


def resolve_provider(
    name: str | None,
    injected: Mapping[str, ProviderFactory] | None = None,
) -> ProviderFactory:
    """Resolve one provider factory by config name (default: vLLM)."""
    factories = provider_factories(injected)
    key = name or DEFAULT_PROVIDER
    try:
        return factories[key]
    except KeyError as error:
        available = ", ".join(sorted(factories))
        raise ValueError(
            f"unknown LLM provider {key!r}; available: {available}"
        ) from error
