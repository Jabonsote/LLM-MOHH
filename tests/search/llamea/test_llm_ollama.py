"""Unit tests for the local-only Ollama adapter."""

import json

import pytest

from mohh.infrastructure.llm import (
    LlmProviderError,
    LlmRequest,
    LlmResponse,
    OllamaProvider,
)
from mohh.search.llamea.generation_config import LlmGenerationConfig


class _Response:
    def __init__(self, payload: dict[str, object]):
        self._body = json.dumps(payload).encode()

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return None

    def read(self):
        return self._body


def test_ollama_adapter_passes_effective_request_and_records_usage(monkeypatch):
    captured = []
    payload = {
        "model": "small-local",
        "response": "CX",
        "prompt_eval_count": 12,
        "eval_count": 2,
        "created_at": "local-response-1",
    }

    def fake_urlopen(request, timeout):
        captured.append((request, timeout))
        return _Response(payload)

    monkeypatch.setattr("mohh.infrastructure.llm_ollama.urlopen", fake_urlopen)
    provider = OllamaProvider("small-local")
    request = LlmRequest("choose CX", "small-local", "smoke-1", (("temperature", 0),))

    response = provider.complete(request)

    sent = json.loads(captured[0][0].data)
    assert sent["prompt"] == "choose CX"
    assert sent["options"] == {"temperature": 0}
    assert captured[0][1] == 1800
    assert response.text == "CX"
    assert response.input_tokens == 12
    assert response.output_tokens == 2
    assert response.prompt_sha256 == request.prompt_sha256
    assert provider.request_records[0].effective_sha256 == request.effective_sha256
    assert provider.attempt_records[0].status == "completed"


def test_ollama_adapter_sends_think_as_protocol_field(monkeypatch):
    captured = []
    payload = {"model": "small-local", "response": "CX"}

    def fake_urlopen(request, timeout):
        captured.append(json.loads(request.data))
        return _Response(payload)

    monkeypatch.setattr("mohh.infrastructure.llm_ollama.urlopen", fake_urlopen)
    OllamaProvider("small-local").complete(
        LlmRequest("choose CX", "small-local", "think-off", (("think", False),))
    )

    assert captured[0]["think"] is False
    assert "think" not in captured[0]["options"]


def test_ollama_adapter_rejects_remote_endpoint():
    with pytest.raises(ValueError, match="local HTTP"):
        OllamaProvider("small-local", "https://example.invalid")


def test_llm_generation_identity_includes_configurable_model_and_parameters():
    config = LlmGenerationConfig.from_mapping(
        {
            "provider": "ollama",
            "model": "small-a",
            "parameters": {"temperature": 0, "num_predict": 8},
            "max_requests": 2,
            "endpoint": "http://127.0.0.1:11434",
        }
    )
    changed = LlmGenerationConfig.from_mapping(
        {**config.to_mapping(), "model": "small-b"}
    )

    assert config.parameters == (("num_predict", 8), ("temperature", 0))
    assert config.identity != changed.identity
    assert LlmGenerationConfig.from_mapping(config.to_mapping()) == config


def test_llm_generation_config_enables_optional_durable_ledger(tmp_path):
    legacy = LlmGenerationConfig("ollama", "small-a")
    enabled = LlmGenerationConfig.from_mapping(
        {
            "provider": "ollama",
            "model": "small-a",
            "ledger_path": str(tmp_path / "llm.jsonl"),
        }
    )

    assert "ledger_path" not in legacy.to_mapping()
    assert enabled.ledger_path == str(tmp_path / "llm.jsonl")
    assert LlmGenerationConfig.from_mapping(enabled.to_mapping()) == enabled
    assert enabled.identity == legacy.identity


def test_llm_generation_identity_does_not_depend_on_ledger_location(tmp_path):
    first = LlmGenerationConfig(
        "ollama", "small-a", ledger_path=str(tmp_path / "one.jsonl")
    )
    second = LlmGenerationConfig(
        "ollama", "small-a", ledger_path=str(tmp_path / "two.jsonl")
    )

    assert first.identity == second.identity


def test_llm_generation_config_rejects_empty_ledger_path():
    with pytest.raises(ValueError, match="ledger path"):
        LlmGenerationConfig("ollama", "small-a", ledger_path=" ")


@pytest.mark.parametrize(
    "endpoint",
    [
        "http://user:password@localhost:8000/v1",
        "https://localhost/v1?api_key=secret",
        "http://localhost/v1#token",
    ],
)
def test_llm_generation_config_rejects_embedded_endpoint_credentials(endpoint):
    with pytest.raises(ValueError, match="must not embed credentials"):
        LlmGenerationConfig("openai-compatible", "local-model", endpoint=endpoint)


def test_disconnect_retries_same_iteration(monkeypatch):
    from http.client import RemoteDisconnected

    from mohh.search.llamea import LLaMEAConfig, LlmProposalGenerator, run_llamea

    provider = OllamaProvider("small-local")
    delays = []

    def respond(request, timeout):
        if not provider.attempt_records:
            raise RemoteDisconnected("connection closed")
        return _Response({"model": provider.model, "response": "1"})

    monkeypatch.setattr("mohh.infrastructure.llm_ollama.urlopen", respond)
    monkeypatch.setattr("mohh.search.llamea._proposal_attempts.sleep", delays.append)
    result = run_llamea(
        2,
        LLaMEAConfig(iterations=1, generation_retries=1),
        generate=LlmProposalGenerator(
            provider, provider.model, str, int, configuration_id="retry"
        ),
        evaluate_cohort=lambda cohort: tuple(float(x.candidate) for x in cohort),
        candidate_fingerprint=str,
    )
    assert delays == [1]
    assert result.generation_failures[0].cause_type == "OLLAMA_DISCONNECTED"
    assert result.accepted == (True,)
    assert len(provider.attempt_records) == 2


def test_ollama_adapter_records_server_failures(monkeypatch):
    def fail_urlopen(*_args, **_kwargs):
        raise TimeoutError("local server timeout")

    monkeypatch.setattr("mohh.infrastructure.llm_ollama.urlopen", fail_urlopen)
    provider = OllamaProvider("small-local")

    with pytest.raises(LlmProviderError, match="local server timeout"):
        provider.complete(LlmRequest("prompt", "small-local", "timeout-1"))

    assert provider.attempt_records[0].status == "error"
    assert provider.attempt_records[0].error is not None
    assert provider.attempt_records[0].error.code == "OLLAMA_TIMEOUT"


def test_ollama_adapter_classifies_truncation_for_adaptive_retry(monkeypatch):
    payload = {
        "model": "small-local",
        "response": "partial",
        "done_reason": "length",
    }

    monkeypatch.setattr(
        "mohh.infrastructure.llm_ollama.urlopen",
        lambda *_args, **_kwargs: _Response(payload),
    )
    provider = OllamaProvider("small-local")

    with pytest.raises(LlmProviderError) as caught:
        provider.complete(LlmRequest("prompt", "small-local", "truncated-1"))

    assert caught.value.error.code == "LLM_TRUNCATED"
    assert caught.value.error.retryable is True


def test_ollama_adapter_captures_thinking_field(monkeypatch):
    payload = {
        "model": "small-local",
        "response": "CX",
        "thinking": "consider both parents",
        "prompt_eval_count": 12,
        "eval_count": 2,
        "created_at": "local-response-2",
    }

    def fake_urlopen(request, timeout):
        return _Response(payload)

    monkeypatch.setattr("mohh.infrastructure.llm_ollama.urlopen", fake_urlopen)
    provider = OllamaProvider("small-local")

    response = provider.complete(LlmRequest("choose CX", "small-local", "think-1"))

    assert response.thinking == "consider both parents"


def test_ollama_adapter_treats_missing_thinking_as_none(monkeypatch):
    payload = {
        "model": "small-local",
        "response": "CX",
        "created_at": "local-response-3",
    }

    def fake_urlopen(request, timeout):
        return _Response(payload)

    monkeypatch.setattr("mohh.infrastructure.llm_ollama.urlopen", fake_urlopen)
    provider = OllamaProvider("small-local")

    response = provider.complete(LlmRequest("choose CX", "small-local", "think-2"))

    assert response.thinking is None


def test_llm_response_rejects_non_string_thinking():
    with pytest.raises(ValueError, match="thinking"):
        LlmResponse("text", "local-model", thinking=42)  # type: ignore[arg-type]
