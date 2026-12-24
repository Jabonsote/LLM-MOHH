"""Local-only Ollama adapter for small, non-billed model experiments."""

import json
import time
from dataclasses import replace
from http.client import IncompleteRead
from urllib.error import HTTPError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from mohh.infrastructure.llm_contracts import (
    GENERATION_TIMEOUT_SECONDS,
    LlmRequest,
    LlmResponse,
)
from mohh.infrastructure.llm_recording import RecordingProvider
from mohh.infrastructure.llm_replay import LlmProviderError
from mohh.infrastructure.llm_usage import LlmError


class _TruncatedGeneration(ValueError):
    """Mark a provider response that can be recovered with a larger budget."""


class OllamaProvider(RecordingProvider):
    """Call the local Ollama generate endpoint and retain request telemetry."""

    def __init__(self, model: str, endpoint: str = "http://127.0.0.1:11434"):
        parsed = urlparse(endpoint)
        if parsed.scheme != "http" or parsed.hostname not in {
            "localhost",
            "127.0.0.1",
            "::1",
        }:
            raise ValueError("Ollama endpoint must use local HTTP")
        if not model.strip() or parsed.path not in ("", "/"):
            raise ValueError("Ollama model or endpoint is invalid")
        super().__init__()
        self.model = model
        self.endpoint = endpoint.rstrip("/")
        self._responses: list[LlmResponse] = []

    @property
    def response_records(self) -> tuple[LlmResponse, ...]:
        """Return the raw local-model responses for scientific persistence."""
        return tuple(self._responses)

    def complete(self, request: LlmRequest) -> LlmResponse:
        if request.model != self.model:
            raise ValueError("Ollama request model does not match provider model")
        started = time.monotonic()
        protocol_parameters = {"model", "prompt", "stream"}.intersection(
            dict(request.parameters)
        )
        try:
            payload = self._generate(request)
            response = self._response(request, payload, started)
        except (OSError, IncompleteRead, ValueError, KeyError) as error:
            reason = getattr(error, "reason", error)
            detail = str(reason) or type(error).__name__
            code = "OLLAMA_LOCAL"
            if isinstance(error, _TruncatedGeneration):
                code = "LLM_TRUNCATED"
            elif isinstance(reason, TimeoutError):
                code = "OLLAMA_TIMEOUT"
            elif isinstance(reason, (ConnectionError, IncompleteRead)):
                code = "OLLAMA_DISCONNECTED"
            failed = self._failure(
                request, str(detail), started, retryable=not protocol_parameters
            )
            failed = replace(
                failed,
                error=LlmError(
                    code,
                    str(detail),
                    failed.error.retryable if failed.error else True,
                ),
            )
            self._responses.append(failed)
            self.record_attempt(request, failed, "error")
            raise LlmProviderError(
                failed.error or LlmError("OLLAMA", str(detail)),
                response_received=isinstance(error, HTTPError),
            ) from error
        self.record_attempt(request, response, "completed")
        self._responses.append(response)
        return response

    def _generate(self, request: LlmRequest) -> dict[str, object]:
        parameters = dict(request.parameters)
        thinking = parameters.pop("think", None)
        body = {
            "model": self.model,
            "prompt": request.prompt,
            "stream": False,
            "options": parameters,
        }
        if thinking is not None:
            body["think"] = bool(thinking)
        encoded = json.dumps(body).encode("utf-8")
        http_request = Request(
            f"{self.endpoint}/api/generate",
            data=encoded,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        # The endpoint is operator-configured, not request-controlled.
        with urlopen(http_request, timeout=GENERATION_TIMEOUT_SECONDS) as response:  # nosec B310
            result = json.loads(response.read())
        if not isinstance(result, dict) or not isinstance(result.get("response"), str):
            raise ValueError("Ollama returned an invalid response")
        if result.get("done") is False or result.get("done_reason") == "length":
            raise _TruncatedGeneration("Ollama returned an incomplete generation")
        if not result["response"].strip():
            raise ValueError("Ollama returned no final answer")
        return result

    def _response(
        self, request: LlmRequest, payload: dict[str, object], started: float
    ) -> LlmResponse:
        model = payload.get("model")
        if model != self.model:
            raise ValueError("Ollama reported a different model")
        return LlmResponse(
            text=str(payload["response"]),
            model=self.model,
            request_id=request.request_id,
            prompt_sha256=request.prompt_sha256,
            effective_sha256=request.effective_sha256,
            parameters=request.parameters,
            input_tokens=_optional_count(payload.get("prompt_eval_count")),
            output_tokens=_optional_count(payload.get("eval_count")),
            latency_ms=(time.monotonic() - started) * 1000,
            response_id=str(payload.get("created_at", request.request_id)),
            thinking=_optional_text(payload.get("thinking")),
        )

    def _failure(
        self,
        request: LlmRequest,
        message: str,
        started: float,
        *,
        retryable: bool = True,
    ) -> LlmResponse:
        return LlmResponse(
            text="",
            model=self.model,
            request_id=request.request_id,
            prompt_sha256=request.prompt_sha256,
            effective_sha256=request.effective_sha256,
            parameters=request.parameters,
            latency_ms=(time.monotonic() - started) * 1000,
            error=LlmError("OLLAMA_LOCAL", message, retryable=retryable),
        )


def _optional_count(value: object) -> int | None:
    return value if type(value) is int and value >= 0 else None


def _optional_text(value: object) -> str | None:
    return value if isinstance(value, str) and value else None
