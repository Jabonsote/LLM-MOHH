"""Token accounting tests for Ollama, Strata, and OpenAI-compatible providers."""

import json
from collections import Counter

from mohh.experiments.llamea_experiment_search import (
    _evaluation_retry_payload,
    _llm_usage_payload,
)
from mohh.experiments.llamea_generation import build_provider_factories
from mohh.infrastructure.llm_contracts import LlmRequest
from mohh.infrastructure.llm_ledger import JsonlLlmLedger
from mohh.infrastructure.llm_ollama import OllamaProvider
from mohh.infrastructure.llm_openai_compatible import OpenAICompatibleProvider
from mohh.infrastructure.llm_recording import DurableRecordingProvider
from mohh.search.llamea import LlmGenerationConfig


def test_search_summary_reports_llm_latency_and_truncation_budget():
    payload = _llm_usage_payload(
        {"r1": {"prompt": "p", "parameters": {"max_tokens": 128}}},
        [
            {"request_id": "r1", "latency_ms": 100},
            {
                "request_id": "r1",
                "latency_ms": 300,
                "error": {"code": "LLM_TRUNCATED"},
            },
            {"request_id": "r1", "latency_ms": 200},
        ],
        Counter({"LLM_TRUNCATED": 1}),
    )

    assert payload["latency_ms_p50"] == 200
    assert payload["latency_ms_p90"] == 300
    assert payload["latency_ms_max"] == 300
    assert payload["prompt_tokens_estimated"]["n"] == 1
    assert payload["truncated_attempts"] == 1
    assert payload["truncated_attempts_by_output_budget"] == {"128": 1}
    assert payload["truncated_attempts_without_reported_usage"] == 1
    assert payload["cost_reports"] == 0


def test_evaluation_summary_excludes_queue_batch_time_from_cell_latency():
    payload = _evaluation_retry_payload(
        [
            {"status": "completed", "elapsed_seconds": 2.0},
            {"status": "failed", "elapsed_seconds": 5.0},
            {
                "status": "failed",
                "elapsed_seconds": 60.0,
                "elapsed_scope": "queue_batch",
                "error": "OSError",
            },
        ],
        [],
    )

    assert payload["cell_durations_seconds"] == {
        "n": 2,
        "p50": 2.0,
        "p90": 5.0,
        "max": 5.0,
    }
    assert payload["failures_by_cause"] == {"OSError": 1}


class _Response:
    def __init__(self, payload: dict[str, object]) -> None:
        self.body = json.dumps(payload).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return None

    def read(self) -> bytes:
        return self.body


def _fake_urlopen(payload: dict[str, object], calls: list[object]):
    def fake(request, timeout):
        calls.append(request)
        return _Response(payload)

    return fake


def _ledger_token_totals(path):
    events = JsonlLlmLedger(path).read_events()
    attempts = [item for item in events if item["event_type"] == "llm.attempt"]
    input_tokens = sum(
        item["payload"]["input_tokens"]
        for item in attempts
        if item["payload"]["input_tokens"] is not None
    )
    output_tokens = sum(
        item["payload"]["output_tokens"]
        for item in attempts
        if item["payload"]["output_tokens"] is not None
    )
    return input_tokens, output_tokens


def test_ollama_token_ledger_maps_prompt_and_eval_counts(tmp_path, monkeypatch):
    calls = []
    payload = {
        "model": "gpt-oss:20b",
        "response": "CX",
        "prompt_eval_count": 12,
        "eval_count": 3,
        "created_at": "local-1",
    }
    monkeypatch.setattr(
        "mohh.infrastructure.llm_ollama.urlopen", _fake_urlopen(payload, calls)
    )

    provider = OllamaProvider("gpt-oss:20b")
    ledger_path = tmp_path / "ollama.jsonl"
    durable = DurableRecordingProvider(provider, JsonlLlmLedger(ledger_path))
    request = LlmRequest(
        "write CX",
        "gpt-oss:20b",
        "req-1",
        (("num_predict", 1024),),
    )

    response = durable.complete(request)

    assert json.loads(calls[0].data)["options"] == {"num_predict": 1024}
    assert response.input_tokens == 12
    assert response.output_tokens == 3
    assert provider.attempt_records[0].input_tokens == 12
    assert provider.attempt_records[0].output_tokens == 3
    assert durable.attempt_records[0].input_tokens == 12
    assert durable.attempt_records[0].output_tokens == 3
    assert _ledger_token_totals(ledger_path) == (12, 3)


def test_vllm_token_ledger_maps_openai_usage_counts(tmp_path, monkeypatch):
    calls = []
    payload = {
        "id": "chat-1",
        "model": "gpt-oss-20b",
        "choices": [{"finish_reason": "stop", "message": {"content": "operator"}}],
        "usage": {"prompt_tokens": 19, "completion_tokens": 8},
    }
    monkeypatch.setattr(
        "mohh.infrastructure.llm_openai_compatible.urlopen",
        _fake_urlopen(payload, calls),
    )

    provider = OpenAICompatibleProvider("http://127.0.0.1:8000/v1")
    ledger_path = tmp_path / "vllm.jsonl"
    durable = DurableRecordingProvider(provider, JsonlLlmLedger(ledger_path))
    request = LlmRequest(
        "write operator",
        "gpt-oss-20b",
        "req-vllm",
        (("max_tokens", 1024),),
    )

    response = durable.complete(request)

    assert json.loads(calls[0].data)["model"] == "gpt-oss-20b"
    assert json.loads(calls[0].data)["max_tokens"] == 1024
    assert response.input_tokens == 19
    assert response.output_tokens == 8
    assert durable.attempt_records[0].input_tokens == 19
    assert durable.attempt_records[0].output_tokens == 8
    assert _ledger_token_totals(ledger_path) == (19, 8)


def test_strata_factory_uses_local_openai_endpoint_and_tokens(tmp_path, monkeypatch):
    calls = []
    payload = {
        "id": "strata-1",
        "model": "qwen4-quantized",
        "choices": [{"message": {"content": "CX"}}],
        "usage": {"prompt_tokens": 25, "completion_tokens": 4},
    }
    monkeypatch.setattr(
        "mohh.infrastructure.llm_openai_compatible.urlopen",
        _fake_urlopen(payload, calls),
    )

    config = LlmGenerationConfig(
        provider="strata",
        model="qwen4-quantized",
        parameters=(("max_tokens", 1024),),
        max_requests=2,
    )
    factories = build_provider_factories(config, None)
    provider = factories["strata"](config)
    assert isinstance(provider, OpenAICompatibleProvider)
    assert provider.endpoint == "http://127.0.0.1:8080/v1"

    ledger_path = tmp_path / "strata.jsonl"
    durable = DurableRecordingProvider(provider, JsonlLlmLedger(ledger_path))
    request = LlmRequest("write CX", "qwen4-quantized", "req-strata")

    response = durable.complete(request)

    assert calls[0].full_url == "http://127.0.0.1:8080/v1/chat/completions"
    assert response.input_tokens == 25
    assert response.output_tokens == 4
    assert _ledger_token_totals(ledger_path) == (25, 4)


def test_missing_token_counts_are_recorded_as_unknown(tmp_path, monkeypatch):
    payload = {
        "model": "gpt-oss:20b",
        "response": "CX",
        "created_at": "local-2",
    }
    monkeypatch.setattr(
        "mohh.infrastructure.llm_ollama.urlopen", _fake_urlopen(payload, [])
    )

    provider = OllamaProvider("gpt-oss:20b")
    ledger_path = tmp_path / "unknown.jsonl"
    durable = DurableRecordingProvider(provider, JsonlLlmLedger(ledger_path))
    request = LlmRequest("write CX", "gpt-oss:20b", "req-unknown")

    response = durable.complete(request)

    assert response.input_tokens is None
    assert response.output_tokens is None
    assert durable.attempt_records[0].input_tokens is None
    assert durable.attempt_records[0].output_tokens is None
    assert _ledger_token_totals(ledger_path) == (0, 0)


def test_multiple_requests_sum_ledger_token_usage(tmp_path, monkeypatch):
    payload = {
        "id": "chat-2",
        "model": "gpt-oss-20b",
        "choices": [{"finish_reason": "stop", "message": {"content": "operator"}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 2},
    }
    monkeypatch.setattr(
        "mohh.infrastructure.llm_openai_compatible.urlopen", _fake_urlopen(payload, [])
    )

    provider = OpenAICompatibleProvider("http://127.0.0.1:8000/v1")
    ledger_path = tmp_path / "multiple.jsonl"
    durable = DurableRecordingProvider(provider, JsonlLlmLedger(ledger_path))

    durable.complete(LlmRequest("first", "gpt-oss-20b", "req-1"))
    durable.complete(LlmRequest("second", "gpt-oss-20b", "req-2"))

    assert len(durable.attempt_records) == 2
    assert _ledger_token_totals(ledger_path) == (20, 4)
