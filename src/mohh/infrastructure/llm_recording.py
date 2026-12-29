"""Shared request and attempt recording for LLM providers."""

from dataclasses import replace

from mohh.infrastructure.llm_contracts import (
    LlmAttemptRecord,
    LlmProvider,
    LlmRequest,
    LlmRequestRecord,
    LlmResponse,
)
from mohh.infrastructure.llm_ledger import JsonlLlmLedger
from mohh.infrastructure.llm_record_payloads import attempt_payloads, request_payload
from mohh.infrastructure.llm_usage import LlmError


class RecordingProvider:
    """Collect immutable request and attempt records for a provider double."""

    def __init__(self, ledger: JsonlLlmLedger | None = None) -> None:
        self._requests: list[LlmRequestRecord] = []
        self._attempts: list[LlmAttemptRecord] = []
        self._requests_by_id: dict[str, LlmRequestRecord] = {}
        self._attempt_counts: dict[str, int] = {}
        self._ledger = ledger

    @property
    def request_records(self) -> tuple[LlmRequestRecord, ...]:
        return tuple(self._requests)

    @property
    def attempt_records(self) -> tuple[LlmAttemptRecord, ...]:
        return tuple(self._attempts)

    def record_attempt(
        self, request: LlmRequest, response: LlmResponse, status: str
    ) -> None:
        request_id = request.request_id or f"request-{len(self._requests)}"
        existing = self._requests_by_id.get(request_id)
        if existing is not None and (
            existing.model != request.model
            or existing.prompt_sha256 != request.prompt_sha256
            or existing.parameters != request.parameters
        ):
            raise ValueError("request identity was reused with different content")
        if existing is None:
            request_record = LlmRequestRecord(
                request_id,
                request.model,
                request.prompt_sha256,
                request.effective_sha256,
                request.parameters,
                request.prompt,
            )
            self._persist_request(request_record)
            self._requests.append(request_record)
            self._requests_by_id[request_id] = request_record
        ordinal = self._attempt_counts.get(request_id, 0)
        attempt_record = LlmAttemptRecord(
            request_id,
            f"{request_id}-attempt-{ordinal}",
            ordinal,
            status,
            response.latency_ms,
            response.input_tokens,
            response.output_tokens,
            response.response_id,
            response.error,
            response.cost,
        )
        self._persist_attempt(attempt_record, response)
        self._attempts.append(attempt_record)
        self._attempt_counts[request_id] = ordinal + 1

    def _persist_request(self, record: LlmRequestRecord) -> None:
        if self._ledger is None:
            return
        self._ledger.append("llm.request", request_payload(record))

    def _persist_attempt(self, record: LlmAttemptRecord, response: LlmResponse) -> None:
        if self._ledger is None:
            return
        attempt, recorded_response = attempt_payloads(record, response)
        self._ledger.append("llm.attempt", attempt)
        self._ledger.append("llm.response", recorded_response)


class DurableRecordingProvider(RecordingProvider):
    """Record a provider's exchanges durably when configured."""

    def __init__(self, provider: LlmProvider, ledger: JsonlLlmLedger) -> None:
        super().__init__(ledger)
        self._provider = provider

    def complete(self, request: LlmRequest) -> LlmResponse:
        try:
            response = self._provider.complete(request)
        except Exception as error:
            provider_error = getattr(error, "error", None)
            if isinstance(provider_error, LlmError):
                safe_error = LlmError(
                    provider_error.code, "provider error", provider_error.retryable
                )
            else:
                error_name = type(error).__name__
                safe_error = LlmError("PROVIDER_EXCEPTION", error_name)
            failed = _failed_response(request, safe_error)
            reported = getattr(error, "response", None)
            if isinstance(reported, LlmResponse):
                failed = replace(
                    failed,
                    latency_ms=reported.latency_ms,
                    input_tokens=reported.input_tokens,
                    output_tokens=reported.output_tokens,
                )
            self.record_attempt(request, failed, "error")
            raise
        recorded_response = _sanitize_response_error(response)
        status = "error" if response.error is not None else "completed"
        self.record_attempt(request, recorded_response, status)
        return response


def _failed_response(request: LlmRequest, error: LlmError) -> LlmResponse:
    return LlmResponse(
        text="",
        model=request.model,
        request_id=request.request_id or None,
        prompt_sha256=request.prompt_sha256,
        effective_sha256=request.effective_sha256,
        parameters=request.parameters,
        error=error,
    )


def _sanitize_response_error(response: LlmResponse) -> LlmResponse:
    if response.error is None:
        return response
    safe_error = LlmError(
        response.error.code,
        "provider error",
        response.error.retryable,
    )
    return replace(response, error=safe_error)
