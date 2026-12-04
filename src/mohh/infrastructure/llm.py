"""Deterministic LLM test doubles and compatibility exports."""

from dataclasses import replace

from mohh.infrastructure.llm_contracts import (
    LlmAttemptRecord,
    LlmProvider,
    LlmRequest,
    LlmRequestRecord,
    LlmResponse,
)
from mohh.infrastructure.llm_recording import RecordingProvider
from mohh.infrastructure.llm_usage import LlmError, TokenUsage


class LlmProviderError(RuntimeError):
    """A provider response reported an execution error."""

    def __init__(self, error: LlmError):
        super().__init__(f"{error.code}: {error.message}")
        self.error = error


class MockProvider(RecordingProvider):
    """Return a fixed response while recording requests and attempts."""

    def __init__(self, response: LlmResponse):
        super().__init__()
        self._response = response

    def complete(self, request: LlmRequest) -> LlmResponse:
        response = self._response
        try:
            _validate_response_identity(request, response, "mock")
        except ValueError as error:
            self.record_attempt(
                request,
                replace(response, error=LlmError("MOCK", str(error))),
                "rejected",
            )
            raise
        status = "error" if response.error is not None else "completed"
        self.record_attempt(request, response, status)
        if response.error is not None:
            raise LlmProviderError(response.error)
        return response


class ReplayProvider(RecordingProvider):
    """Replay finite responses after validating request identity and order."""

    def __init__(self, responses: tuple[LlmResponse, ...]):
        super().__init__()
        if not isinstance(responses, tuple):
            raise TypeError("replay responses must be a tuple")
        if any(not isinstance(response, LlmResponse) for response in responses):
            raise TypeError("replay responses must contain LlmResponse values")
        self._responses = responses
        self._index = 0

    def complete(self, request: LlmRequest) -> LlmResponse:
        if self._index >= len(self._responses):
            raise RuntimeError("replay provider exhausted")
        response = self._responses[self._index]
        try:
            self._validate(request, response)
        except ValueError as error:
            self.record_attempt(
                request,
                replace(response, error=LlmError("REPLAY", str(error))),
                "rejected",
            )
            raise
        self.record_attempt(
            request, response, "error" if response.error else "completed"
        )
        self._index += 1
        if response.error is not None:
            raise LlmProviderError(response.error)
        return response

    def _validate(self, request: LlmRequest, response: LlmResponse) -> None:
        _validate_response_identity(request, response, "replay")
        if request.request_id and request.request_id != f"replay-{self._index}":
            raise ValueError("replay request order does not match request")
        if any(item.request_id == request.request_id for item in self._requests):
            raise ValueError("replay request order does not match request")


def _validate_response_identity(
    request: LlmRequest, response: LlmResponse, source: str
) -> None:
    if response.model != request.model:
        raise ValueError(f"{source} model does not match request")
    if response.request_id not in (None, request.request_id):
        raise ValueError(f"{source} request identity does not match request")
    if response.prompt_sha256 not in (None, request.prompt_sha256):
        raise ValueError(f"{source} prompt hash does not match request")
    if response.effective_sha256 not in (None, request.effective_sha256):
        raise ValueError(f"{source} request hash does not match request")
    if response.parameters not in (None, request.parameters):
        raise ValueError(f"{source} parameters do not match request")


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
