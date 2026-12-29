"""Tests for the OpenAI-compatible vLLM endpoint adapter."""

import json
from dataclasses import replace

import pytest

from mohh.infrastructure.llm import (
    LlmProviderError,
    LlmRequest,
    OpenAICompatibleProvider,
    validate_response_identity,
)


class _Response:
    def __init__(self, payload: dict[str, object]) -> None:
        self.body = json.dumps(payload).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return None

    def read(self) -> bytes:
        return self.body


def test_vllm_adapter_sends_configured_request_and_records_usage(monkeypatch):
    calls = []
    payload = {
        "id": "chatcmpl-local-1",
        "model": "qwen-local-revision",
        "choices": [{"message": {"content": "operator code"}}],
        "usage": {"prompt_tokens": 19, "completion_tokens": 8},
    }

    def fake_urlopen(request, timeout):
        calls.append((request, timeout))
        return _Response(payload)

    monkeypatch.setattr(
        "mohh.infrastructure.llm_openai_compatible.urlopen", fake_urlopen
    )
    provider = OpenAICompatibleProvider("http://127.0.0.1:8000/v1", timeout_seconds=7)
    request = LlmRequest(
        "generate an operator",
        "qwen-local",
        "request-local-1",
        (("temperature", 0), ("max_tokens", 32)),
    )

    response = provider.complete(request)

    sent = json.loads(calls[0][0].data)
    assert calls[0][0].full_url == "http://127.0.0.1:8000/v1/chat/completions"
    assert calls[0][1] == 7
    assert sent["model"] == "qwen-local"
    assert sent["messages"] == [{"role": "user", "content": "generate an operator"}]
    assert sent["temperature"] == 0
    assert sent["max_tokens"] == 32
    assert response.text == "operator code"
    assert response.model == "qwen-local-revision"
    assert response.input_tokens == 19
    assert response.output_tokens == 8
    assert response.request_id == request.request_id
    validate_response_identity(request, response, "vLLM")
    with pytest.raises(ValueError, match="model does not match"):
        validate_response_identity(
            request, replace(response, effective_sha256="0" * 64), "vLLM"
        )
    assert provider.request_records[0].effective_sha256 == request.effective_sha256
    assert provider.attempt_records[0].response_id == "chatcmpl-local-1"


@pytest.mark.parametrize(
    "endpoint",
    (
        "file:///tmp/endpoint",
        "http://user:secret@localhost:8000",
        "http://localhost:8000?token=secret",
        "http://localhost:8000#fragment",
    ),
)
def test_vllm_adapter_rejects_unsafe_or_ambiguous_endpoint(endpoint):
    with pytest.raises(ValueError, match="endpoint URL"):
        OpenAICompatibleProvider(endpoint)


def test_vllm_adapter_records_malformed_completion(monkeypatch):
    monkeypatch.setattr(
        "mohh.infrastructure.llm_openai_compatible.urlopen",
        lambda *_args, **_kwargs: _Response({"choices": []}),
    )
    provider = OpenAICompatibleProvider("http://127.0.0.1:8000")

    with pytest.raises(LlmProviderError, match="no completion choice"):
        provider.complete(LlmRequest("prompt", "local-model", "request-bad"))

    assert provider.attempt_records[0].status == "error"
    assert provider.attempt_records[0].input_tokens is None
    assert provider.attempt_records[0].output_tokens is None


@pytest.mark.parametrize(
    "code, retryable", [(401, False), (429, True), (503, True), (None, True)]
)
def test_vllm_transport_retry(monkeypatch, code, retryable):
    from urllib.error import HTTPError

    def fail(*args, **kwargs):
        if code is None:
            raise ConnectionResetError("disconnected")
        raise HTTPError("http://localhost", code, "failed", {}, None)

    monkeypatch.setattr("mohh.infrastructure.llm_openai_compatible.urlopen", fail)
    provider = OpenAICompatibleProvider("http://localhost:8000")
    with pytest.raises(LlmProviderError) as caught:
        provider.complete(LlmRequest("prompt", "local-model", "request-bad"))
    assert caught.value.error.retryable is retryable
    assert len(provider.attempt_records) == 1


def test_vllm_allows_long_generations():
    assert OpenAICompatibleProvider("http://localhost:8000").timeout_seconds == 1800


def test_vllm_adapter_rejects_nonpositive_timeout():
    with pytest.raises(ValueError, match="timeout"):
        OpenAICompatibleProvider("http://localhost:8000", timeout_seconds=0)


def test_vllm_adapter_rejects_parameters_that_override_protocol_fields():
    provider = OpenAICompatibleProvider("http://localhost:8000")

    with pytest.raises(LlmProviderError, match="protocol fields"):
        provider.complete(
            LlmRequest("prompt", "local-model", "reserved-1", (("stream", True),))
        )

    assert provider.attempt_records[0].status == "error"
    assert provider.attempt_records[0].error is not None
    assert provider.attempt_records[0].error.retryable is False


@pytest.mark.parametrize(
    ("finish", "content"),
    [
        ("length", "partial"),
        ("stop", ""),
        ("stop", "  "),
        ("content_filter", "x"),
        (None, "x"),
    ],
)
def test_incomplete_answer_never_becomes_source(monkeypatch, finish, content):
    provider = OpenAICompatibleProvider("http://localhost:8000")
    choice = {
        "finish_reason": finish,
        "message": {"content": content, "reasoning_content": "draft"},
    }
    monkeypatch.setattr(
        provider, "_complete_request", lambda request: {"choices": [choice]}
    )
    with pytest.raises(LlmProviderError) as caught:
        provider.complete(LlmRequest("prompt", "openai/gpt-oss-20b", "test-1"))
    assert caught.value.response_received
    if finish == "length":
        assert caught.value.error.code == "LLM_TRUNCATED"
        assert caught.value.error.retryable


def test_gpt_oss_requires_explicit_completion(monkeypatch):
    provider = OpenAICompatibleProvider("http://localhost:8000")
    payload = {"choices": [{"message": {"content": "draft"}}]}
    monkeypatch.setattr(provider, "_complete_request", lambda request: payload)
    with pytest.raises(LlmProviderError, match="finish"):
        provider.complete(LlmRequest("prompt", "openai/gpt-oss-20b", "test-2"))


def test_durable_truncation_keeps_usage(monkeypatch, tmp_path):
    from mohh.infrastructure.llm_recording import (
        DurableRecordingProvider,
        JsonlLlmLedger,
    )

    provider = OpenAICompatibleProvider("http://localhost:8000")
    payload = {
        "choices": [{"finish_reason": "length"}],
        "usage": {"prompt_tokens": 42, "completion_tokens": 8192},
    }
    monkeypatch.setattr(provider, "_complete_request", lambda request: payload)
    path = tmp_path / "events.jsonl"
    recorder = DurableRecordingProvider(provider, JsonlLlmLedger(path))
    with pytest.raises(LlmProviderError):
        recorder.complete(LlmRequest("prompt", "openai/gpt-oss-20b", "test-1"))
    attempt = json.loads(path.read_text().splitlines()[-2])["payload"]
    assert (attempt["input_tokens"], attempt["output_tokens"]) == (42, 8192)
    assert attempt["latency_ms"] >= 0
