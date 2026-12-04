"""Deterministic LLM test doubles and compatibility exports."""

from dataclasses import replace

from mohh.infrastructure.llm_contracts import (
    LlmAttemptRecord,
    LlmError,
    LlmProvider,
    LlmRequest,
    LlmRequestRecord,
    LlmResponse,
    TokenUsage,
)


class LlmProviderError(RuntimeError):
    """A provider response reported an execution error."""

    def __init__(self, error: LlmError):
        super().__init__(f"{error.code}: {error.message}")
        self.error = error


class _RecordingProvider:
    def __init__(self) -> None:
        self._requests: list[LlmRequestRecord] = []
        self._attempts: list[LlmAttemptRecord] = []

    @property
    def request_records(self) -> tuple[LlmRequestRecord, ...]:
        return tuple(self._requests)

    @property
    def attempt_records(self) -> tuple[LlmAttemptRecord, ...]:
        return tuple(self._attempts)

    def _attempt(self, request: LlmRequest, response: LlmResponse, status: str) -> None:
        request_id = request.request_id or f"request-{len(self._requests)}"
        if request_id not in {item.request_id for item in self._requests}:
            self._requests.append(
                LlmRequestRecord(
                    request_id,
                    request.model,
                    request.prompt_sha256,
                    request.parameters,
                )
            )
        ordinal = sum(item.request_id == request_id for item in self._attempts)
        self._attempts.append(
            LlmAttemptRecord(
                request_id,
                f"{request_id}-attempt-{ordinal}",
                ordinal,
                status,
                response.latency_ms,
                response.input_tokens,
                response.output_tokens,
                response.response_id,
                response.error,
            )
        )


class MockProvider(_RecordingProvider):
    """Return a fixed response while recording requests and attempts."""

    def __init__(self, response: LlmResponse):
        super().__init__()
        self._response = response

    def complete(self, request: LlmRequest) -> LlmResponse:
        response = self._response
        status = "error" if response.error is not None else "completed"
        self._attempt(request, response, status)
        if response.error is not None:
            raise LlmProviderError(response.error)
        return response


class ReplayProvider(_RecordingProvider):
    """Replay finite responses after validating request identity and order."""

    def __init__(self, responses: tuple[LlmResponse, ...]):
        super().__init__()
        self._responses = responses
        self._index = 0

    def complete(self, request: LlmRequest) -> LlmResponse:
        if self._index >= len(self._responses):
            raise RuntimeError("replay provider exhausted")
        response = self._responses[self._index]
        try:
            self._validate(request, response)
        except ValueError as error:
            self._attempt(
                request,
                replace(response, error=LlmError("REPLAY", str(error))),
                "rejected",
            )
            raise
        self._attempt(request, response, "error" if response.error else "completed")
        self._index += 1
        if response.error is not None:
            raise LlmProviderError(response.error)
        return response

    def _validate(self, request: LlmRequest, response: LlmResponse) -> None:
        if response.model != request.model:
            raise ValueError("replay model does not match request")
        if response.prompt_sha256 not in (None, request.prompt_sha256):
            raise ValueError("replay prompt does not match request")
        if response.parameters not in (None, request.parameters):
            raise ValueError("replay parameters do not match request")
        if response.request_id not in (None, request.request_id):
            raise ValueError("replay request identity does not match request")
        if request.request_id and request.request_id != f"replay-{self._index}":
            raise ValueError("replay request order does not match request")
        if any(item.request_id == request.request_id for item in self._requests):
            raise ValueError("replay request order does not match request")


__all__ = [
    "LlmAttemptRecord",
    "LlmError",
    "LlmProvider",
    "LlmProviderError",
    "LlmRequest",
    "LlmRequestRecord",
    "LlmResponse",
    "MockProvider",
    "ReplayProvider",
    "TokenUsage",
]
