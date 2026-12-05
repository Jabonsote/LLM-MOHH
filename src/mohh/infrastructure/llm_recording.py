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
from mohh.infrastructure.llm_usage import CostUsage, LlmError


class RecordingProvider:
    """Collect immutable request and attempt records for a provider double."""

    def __init__(self, ledger: JsonlLlmLedger | None = None) -> None:
        self._requests: list[LlmRequestRecord] = []
        self._attempts: list[LlmAttemptRecord] = []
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
        existing = next(
            (item for item in self._requests if item.request_id == request_id), None
        )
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
        ordinal = sum(item.request_id == request_id for item in self._attempts)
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

    def _persist_request(self, record: LlmRequestRecord) -> None:
        if self._ledger is None:
            return
        self._ledger.append(
            "llm.request",
            {
                "request_id": record.request_id,
                "model": record.model,
                "prompt": record.prompt,
                "prompt_sha256": record.prompt_sha256,
                "effective_sha256": record.effective_sha256,
                "parameters": dict(record.parameters),
            },
        )

    def _persist_attempt(self, record: LlmAttemptRecord, response: LlmResponse) -> None:
        if self._ledger is None:
            return
        self._ledger.append(
            "llm.attempt",
            {
                "request_id": record.request_id,
                "attempt_id": record.attempt_id,
                "ordinal": record.ordinal,
                "status": record.status,
                "latency_ms": record.latency_ms,
                "input_tokens": record.input_tokens,
                "output_tokens": record.output_tokens,
                "cost": _cost_payload(record.cost),
                "error": _error_payload(record.error),
                "response_id": record.response_id,
            },
        )
        self._ledger.append(
            "llm.response",
            {
                "request_id": record.request_id,
                "attempt_id": record.attempt_id,
                "text": response.text,
                "model": response.model,
                "tokens": response.tokens,
                "input_tokens": response.input_tokens,
                "output_tokens": response.output_tokens,
                "latency_ms": response.latency_ms,
                "response_id": response.response_id,
                "cost": _cost_payload(response.cost),
                "error": _error_payload(response.error),
            },
        )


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
            self.record_attempt(request, _failed_response(request, safe_error), "error")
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


def _cost_payload(cost: CostUsage | None) -> dict[str, object] | None:
    if cost is None:
        return None
    return {"amount": cost.amount, "currency": cost.currency, "basis": cost.basis}


def _error_payload(error: LlmError | None) -> dict[str, object] | None:
    if error is None:
        return None
    return {
        "code": error.code,
        "message": error.message,
        "retryable": error.retryable,
    }
