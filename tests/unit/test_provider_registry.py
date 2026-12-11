"""LLM provider registry: built-ins, defaults, overrides and extensions."""

import pytest

from mohh.infrastructure.provider_registry import (
    BUILTIN_PROVIDERS,
    DEFAULT_PROVIDER,
    provider_factories,
    resolve_provider,
)
from mohh.search.llamea.generation_config import LlmGenerationConfig


def _config(provider: str) -> LlmGenerationConfig:
    return LlmGenerationConfig(provider=provider, model="model-x")


def test_default_provider_is_vllm() -> None:
    assert DEFAULT_PROVIDER == "vllm"
    assert resolve_provider(None) is BUILTIN_PROVIDERS["vllm"]
    assert resolve_provider("") is BUILTIN_PROVIDERS["vllm"]


def test_builtin_providers_are_registered() -> None:
    assert set(BUILTIN_PROVIDERS) == {
        "commandcode",
        "ollama",
        "openai-compatible",
        "strata",
        "vllm",
    }
    for name in BUILTIN_PROVIDERS:
        assert resolve_provider(name) is BUILTIN_PROVIDERS[name]


def test_qwen38_mxfp4_reasoning_spec() -> None:
    from mohh.infrastructure.reasoning_registry import resolve

    spec = resolve("RedHatAI/Qwen3.8-27B-MXFP4")
    assert spec.parser == "qwen3"
    assert spec.toggle is True
    assert spec.code_in_reasoning is True
    assert spec.env == {"VLLM_USE_RUST_FRONTEND": "1"}
    assert "--tool-call-parser qwen3_coder" in spec.server_args


def test_generation_config_defaults_to_vllm() -> None:
    config = LlmGenerationConfig.from_mapping({"model": "m"})
    assert config.provider == "vllm"


def test_injected_factory_overrides_builtin() -> None:
    sentinel = lambda settings: object()  # noqa: E731
    factories = provider_factories({"vllm": sentinel})
    assert factories["vllm"] is sentinel
    assert resolve_provider("vllm", {"vllm": sentinel}) is sentinel


def test_new_provider_via_injection_needs_no_code_change() -> None:
    def factory(settings):
        return object()

    factories = provider_factories({"my-api": factory})
    assert factories["my-api"] is factory


def test_unknown_provider_lists_available() -> None:
    with pytest.raises(ValueError, match="unknown LLM provider"):
        resolve_provider("nope")


def test_provider_module_extension(monkeypatch, tmp_path) -> None:
    module = tmp_path / "my_providers.py"
    module.write_text(
        "def register():\n    return {'my-local': lambda settings: object()}\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv("MOHH_PROVIDER_MODULES", "my_providers")
    factories = provider_factories()
    assert "my-local" in factories
    assert callable(factories["my-local"])


def test_provider_module_without_register_is_rejected(monkeypatch, tmp_path) -> None:
    module = tmp_path / "bad_providers.py"
    module.write_text("VALUE = 1\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv("MOHH_PROVIDER_MODULES", "bad_providers")
    with pytest.raises(ValueError, match="register"):
        provider_factories()
