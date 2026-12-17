"""Tests for durable, append-only LLM JSONL recording."""

import json

import pytest

from mohh.infrastructure.llm import MockProvider
from mohh.infrastructure.llm_contracts import LlmRequest, LlmResponse
from mohh.infrastructure.llm_ledger import JsonlLlmLedger, LlmLedgerError
from mohh.infrastructure.llm_recording import RecordingProvider
from mohh.infrastructure.llm_usage import CostUsage, LlmError
from mohh.search.llamea import LlmGenerationConfig, build_proposal_generator


class _ProviderDouble(RecordingProvider):
    def __init__(self, ledger: JsonlLlmLedger | None = None) -> None:
        super().__init__(ledger)

    def complete(self, request: LlmRequest) -> LlmResponse:
        response = LlmResponse(
            "answer",
            "local-model",
            input_tokens=7,
            output_tokens=2,
            latency_ms=12.5,
            response_id="response-1",
            cost=CostUsage(0.0, "USD", "provider_reported"),
        )
        self.record_attempt(request, response, "completed")
        return response


def test_provider_appends_request_attempt_and_response_before_return(tmp_path) -> None:
    path = tmp_path / "ledger.jsonl"
    provider = _ProviderDouble(JsonlLlmLedger(path))

    response = provider.complete(
        LlmRequest("effective prompt", "local-model", "req-1", (("top_p", 0.9),))
    )

    events = JsonlLlmLedger(path).read_events()
    assert response.text == "answer"
    assert [event["event_type"] for event in events] == [
        "llm.request",
        "llm.attempt",
        "llm.response",
    ]
    assert events[0]["payload"]["prompt"] == "effective prompt"
    assert events[0]["payload"]["parameters"] == {"top_p": 0.9}
    assert events[2]["payload"]["text"] == "answer"
    assert events[2]["payload"]["input_tokens"] == 7
    assert events[2]["payload"]["cost"]["amount"] == 0.0
    assert all(event["schema_version"] == 1 for event in events)
    assert all(len(event["event_sha256"]) == 64 for event in events)


def test_ledger_appends_and_reopens_with_verified_hash_chain(tmp_path) -> None:
    path = tmp_path / "events.jsonl"
    ledger = JsonlLlmLedger(path)
    ledger.append("custom.one", {"value": 1})
    JsonlLlmLedger(path).append("custom.two", {"value": 2})

    reopened = JsonlLlmLedger(path)
    assert [event["event_type"] for event in reopened.read_events()] == [
        "custom.one",
        "custom.two",
    ]
    assert path.read_bytes().endswith(b"\n")


def test_unknown_event_and_payload_fields_are_preserved(tmp_path) -> None:
    path = tmp_path / "extensions.jsonl"
    JsonlLlmLedger(path).append("future.event", {"future_payload": {"x": 4}})
    event = json.loads(path.read_text(encoding="utf-8"))
    event["future_event_field"] = "retained"
    unsigned = {key: value for key, value in event.items() if key != "event_sha256"}
    import hashlib

    event["event_sha256"] = hashlib.sha256(
        json.dumps(
            unsigned, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode()
    ).hexdigest()
    path.write_text(json.dumps(event, separators=(",", ":")) + "\n", encoding="utf-8")

    loaded = JsonlLlmLedger(path).read_events()[0]
    assert loaded["future_event_field"] == "retained"
    assert loaded["payload"] == {"future_payload": {"x": 4}}


@pytest.mark.parametrize("contents", [b'{"broken":', b'{"schema_version":1}\n'])
def test_truncated_or_malformed_jsonl_is_rejected(tmp_path, contents: bytes) -> None:
    path = tmp_path / "broken.jsonl"
    path.write_bytes(contents)

    with pytest.raises(LlmLedgerError):
        JsonlLlmLedger(path)


def test_tampering_with_complete_event_is_rejected(tmp_path) -> None:
    path = tmp_path / "tampered.jsonl"
    JsonlLlmLedger(path).append("test", {"value": "original"})
    record = json.loads(path.read_text(encoding="utf-8"))
    record["payload"]["value"] = "changed"
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")

    with pytest.raises(LlmLedgerError, match="hash mismatch"):
        JsonlLlmLedger(path)


def test_append_failure_propagates_and_does_not_record_memory(
    tmp_path, monkeypatch
) -> None:
    ledger = JsonlLlmLedger(tmp_path / "failure.jsonl")
    provider = _ProviderDouble(ledger)

    def fail(*args, **kwargs):
        raise OSError("disk unavailable")

    monkeypatch.setattr(ledger, "append", fail)
    with pytest.raises(OSError, match="disk unavailable"):
        provider.complete(LlmRequest("prompt", "local-model", "disk-failure"))
    assert provider.request_records == ()
    assert provider.attempt_records == ()


def test_recording_provider_remains_memory_only_by_default(tmp_path) -> None:
    path = tmp_path / "not-created.jsonl"
    provider = _ProviderDouble()
    provider.complete(LlmRequest("prompt", "local-model", "memory-only"))

    assert provider.request_records
    assert provider.attempt_records
    assert not path.exists()


def test_error_and_response_fields_are_recorded_without_credentials(tmp_path) -> None:
    path = tmp_path / "failed.jsonl"
    provider = _ProviderDouble(JsonlLlmLedger(path))
    request = LlmRequest("prompt", "local-model", "request-failed")
    response = LlmResponse(
        "provider returned an error",
        "local-model",
        error=LlmError("TEMPORARY", "service unavailable", retryable=True),
    )
    provider.record_attempt(request, response, "error")

    events = JsonlLlmLedger(path).read_events()
    assert events[-1]["payload"]["error"] == {
        "code": "TEMPORARY",
        "message": "service unavailable",
        "retryable": True,
    }
    assert "authorization" not in path.read_text(encoding="utf-8").lower()


def test_sensitive_payload_keys_are_rejected(tmp_path) -> None:
    ledger = JsonlLlmLedger(tmp_path / "safe.jsonl")
    with pytest.raises(ValueError, match="sensitive field"):
        ledger.append("unsafe", {"headers": {"Authorization": "secret"}})
    assert ledger.read_events() == ()


def test_configured_composition_persists_exchange_with_request_identity(tmp_path):
    path = tmp_path / "experiment" / "llm.jsonl"
    response = LlmResponse("proposal", "local-model", response_id="response-7")
    provider = MockProvider(response)
    config = LlmGenerationConfig(
        "mock",
        "local-model",
        parameters=(("temperature", 0.1),),
        ledger_path=str(path),
    )
    generator = build_proposal_generator(
        config,
        {"mock": lambda _settings: provider},
        lambda candidate: f"improve {candidate}",
        str,
    )

    assert generator("parent", 0) == "proposal"

    events = JsonlLlmLedger(path).read_events()
    payloads = [event["payload"] for event in events]
    assert [event["event_type"] for event in events] == [
        "llm.request",
        "llm.attempt",
        "llm.response",
    ]
    assert payloads[0]["request_id"] == "llamea-0"
    assert payloads[1]["request_id"] == payloads[0]["request_id"]
    assert payloads[2]["request_id"] == payloads[0]["request_id"]
    assert payloads[2]["response_id"] == "response-7"
    assert payloads[2]["text"] == "proposal"
    assert "authorization" not in path.read_text(encoding="utf-8").lower()


def test_configured_composition_does_not_persist_exception_credentials(tmp_path):
    path = tmp_path / "failed.jsonl"

    class FailingProvider(RecordingProvider):
        def complete(self, request: LlmRequest) -> LlmResponse:
            raise RuntimeError("Authorization: Bearer do-not-persist")

    generator = build_proposal_generator(
        LlmGenerationConfig("mock", "local-model", ledger_path=str(path)),
        {"mock": lambda _settings: FailingProvider()},
        str,
        str,
    )

    with pytest.raises(RuntimeError, match="Authorization"):
        generator("parent", 0)

    content = path.read_text(encoding="utf-8")
    events = JsonlLlmLedger(path).read_events()
    assert "do-not-persist" not in content
    assert [event["event_type"] for event in events] == [
        "llm.request",
        "llm.attempt",
        "llm.response",
    ]
    assert events[-1]["payload"]["error"]["message"] == "RuntimeError"


def test_configured_composition_keeps_ledger_disabled_by_default(tmp_path):
    path = tmp_path / "disabled.jsonl"
    provider = MockProvider(LlmResponse("proposal", "local-model"))
    generator = build_proposal_generator(
        LlmGenerationConfig("mock", "local-model"),
        {"mock": lambda _settings: provider},
        str,
        str,
    )

    assert generator("parent", 0) == "proposal"
    assert provider.request_records
    assert not path.exists()
