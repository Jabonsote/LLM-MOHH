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
    from mohh.experiments.llamea_generation import _ollama_provider

    return _ollama_provider(settings)


def _openai(settings: "LlmGenerationConfig") -> "LlmProvider":
    from mohh.experiments.llamea_generation import _openai_provider

    return _openai_provider(settings, "vllm")


def _strata(settings: "LlmGenerationConfig") -> "LlmProvider":
    from mohh.experiments.llamea_generation import _openai_provider

    return _openai_provider(settings, "strata")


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
