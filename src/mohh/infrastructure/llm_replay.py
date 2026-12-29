"""Replay provider and identity helpers for deterministic LLM tests."""

import hashlib
import json
from collections.abc import Mapping
from dataclasses import replace

from mohh.infrastructure.llm_contracts import LlmRequest, LlmResponse
from mohh.infrastructure.llm_recording import RecordingProvider
from mohh.infrastructure.llm_usage import LlmError


class LlmProviderError(RuntimeError):
    """A provider response reported an execution error."""

    def __init__(
        self,
        error: LlmError,
        *,
        response_received: bool = False,
        response: LlmResponse | None = None,
    ):
        self.response = response
        super().__init__(f"{error.code}: {error.message}")
        self.error = error
        self.response_received = response_received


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
            validate_replay_response(request, response)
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
            raise LlmProviderError(response.error, response_received=True)
        return response

    def snapshot_state(self) -> dict[str, object]:
        """Capture the replay cursor and bind it to the exact response corpus."""
        return {
            "schema": "replay-provider-1",
            "index": self._index,
            "responses_sha256": response_corpus_digest(self._responses),
        }

    def restore_state(self, state: Mapping[str, object]) -> None:
        """Restore only a cursor created for this exact replay corpus."""
        if set(state) != {"schema", "index", "responses_sha256"}:
            raise ValueError("replay checkpoint has an invalid structure")
        index = state.get("index")
        if (
            state.get("schema") != "replay-provider-1"
            or state.get("responses_sha256") != response_corpus_digest(self._responses)
            or type(index) is not int
            or not 0 <= index <= len(self._responses)
        ):
            raise ValueError("replay checkpoint does not match provider state")
        self._index = index


def validate_replay_response(request: LlmRequest, response: LlmResponse) -> None:
    """Require a replay response bound to all effective request fields."""
    if not request.request_id:
        raise ValueError("replay requests require an explicit request identity")
    if response.model != request.model:
        raise ValueError("replay model does not match request")
    if response.request_id is None:
        raise ValueError("replay response is not bound to a request identity")
    if response.prompt_sha256 is None or response.effective_sha256 is None:
        raise ValueError("replay response is missing request hashes")
    if response.parameters is None:
        raise ValueError("replay response is missing generation parameters")
    validate_response_identity(request, response, "replay")


def validate_response_identity(
    request: LlmRequest, response: LlmResponse, source: str
) -> None:
    """Validate optional response identity fields against one request."""
    if response.model != request.model and (
        response.effective_sha256 != request.effective_sha256
    ):
        raise ValueError(f"{source} model does not match request")
    if response.request_id not in (None, request.request_id):
        raise ValueError(f"{source} request identity does not match request")
    if response.prompt_sha256 not in (None, request.prompt_sha256):
        raise ValueError(f"{source} prompt hash does not match request")
    if response.parameters not in (None, request.parameters):
        raise ValueError(f"{source} parameters do not match request")
    if response.effective_sha256 not in (None, request.effective_sha256):
        raise ValueError(f"{source} request hash does not match request")


def response_corpus_digest(responses: tuple[LlmResponse, ...]) -> str:
    """Hash every replay-relevant response field, including cost basis."""
    records = [_response_record(item) for item in responses]
    payload = json.dumps(records, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _response_record(item: LlmResponse) -> dict[str, object]:
    cost = item.cost
    error = item.error
    return {
        "text": item.text,
        "model": item.model,
        "request_id": item.request_id,
        "prompt_sha256": item.prompt_sha256,
        "effective_sha256": item.effective_sha256,
        "parameters": item.parameters,
        "response_id": item.response_id,
        "tokens": item.tokens,
        "input_tokens": item.input_tokens,
        "output_tokens": item.output_tokens,
        "latency_ms": item.latency_ms,
        "thinking": item.thinking,
        "cost": None
        if cost is None
        else {"amount": cost.amount, "currency": cost.currency, "basis": cost.basis},
        "error": None
        if error is None
        else {"code": error.code, "message": error.message},
    }
