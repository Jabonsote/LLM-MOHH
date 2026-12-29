"""Provider for vLLM and other OpenAI-compatible chat-completion endpoints."""

import json
import time
from http.client import IncompleteRead
from urllib.error import HTTPError, URLError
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
from mohh.infrastructure.reasoning_registry import resolve as resolve_reasoning

_TRUNCATED = "LLM completion truncated at token limit"


class OpenAICompatibleProvider(RecordingProvider):
    """Call `/v1/chat/completions` without coupling search to the server."""

    def __init__(
        self, endpoint: str, timeout_seconds: int = GENERATION_TIMEOUT_SECONDS
    ) -> None:
        parsed = urlparse(endpoint)
        if (
            parsed.scheme not in {"http", "https"}
            or parsed.hostname is None
            or parsed.username is not None
            or parsed.password is not None
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("OpenAI-compatible endpoint URL is invalid")
        if type(timeout_seconds) is not int or timeout_seconds < 1:
            raise ValueError("LLM timeout must be a positive integer")
        super().__init__()
        self.endpoint = endpoint.rstrip("/")
        self.timeout_seconds = timeout_seconds

    def complete(self, request: LlmRequest) -> LlmResponse:
        started = time.monotonic()
        protocol_parameters = {"model", "messages", "stream"}.intersection(
            dict(request.parameters)
        )
        payload: dict[str, object] | None = None
        try:
            payload = self._complete_request(request)
            response = self._parse_response(request, payload, started)
        except (
            HTTPError,
            URLError,
            TimeoutError,
            ConnectionError,
            IncompleteRead,
            ValueError,
            KeyError,
            IndexError,
        ) as error:
            detail = getattr(error, "reason", str(error))
            response = self._failure(
                request,
                str(detail),
                started,
                retryable=not protocol_parameters
                and not (
                    isinstance(error, HTTPError) and error.code in (401, 403, 404)
                ),
                payload=payload,
            )
            self.record_attempt(request, response, "error")
            raise LlmProviderError(
                response.error or LlmError("LLM_ENDPOINT", str(detail)),
                response_received=payload is not None or isinstance(error, HTTPError),
                response=response,
            ) from error
        self.record_attempt(request, response, "completed")
        return response

    def _complete_request(self, request: LlmRequest) -> dict[str, object]:
        parameters = dict(request.parameters)
        reserved = {"model", "messages", "stream"}.intersection(parameters)
        if reserved:
            raise ValueError("LLM parameters cannot override protocol fields")
        spec = resolve_reasoning(request.model)
        thinking = parameters.pop("think", None)
        body: dict[str, object] = {
            "model": request.model,
            "messages": [{"role": "user", "content": request.prompt}],
            "stream": False,
            **parameters,
        }
        if thinking is not None and spec.toggle:
            body["chat_template_kwargs"] = {"enable_thinking": bool(thinking)}
        http_request = Request(
            self._completion_url(),
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        # The endpoint is operator-configured, not request-controlled.
        with urlopen(http_request, timeout=self.timeout_seconds) as result:  # nosec B310
            payload = json.loads(result.read())
        if not isinstance(payload, dict):
            raise ValueError("LLM endpoint returned a non-object response")
        return payload

    def _completion_url(self) -> str:
        suffix = (
            "/chat/completions"
            if urlparse(self.endpoint).path.rstrip("/").endswith("/v1")
            else "/v1/chat/completions"
        )
        return f"{self.endpoint}{suffix}"

    def _parse_response(
        self, request: LlmRequest, payload: dict[str, object], started: float
    ) -> LlmResponse:
        choices = payload.get("choices")
        if (
            not isinstance(choices, list)
            or not choices
            or not isinstance(choices[0], dict)
        ):
            raise ValueError("LLM endpoint returned no completion choice")
        finish = choices[0].get(
            "finish_reason", None if "gpt-oss" in request.model.lower() else "stop"
        )
        if finish == "length":
            raise ValueError(_TRUNCATED)
        if finish != "stop":
            raise ValueError("LLM completion did not finish normally")
        message = choices[0].get("message")
        if not isinstance(message, dict) or not isinstance(message.get("content"), str):
            raise ValueError("LLM endpoint completion content is invalid")
        reasoning = message.get("reasoning_content")
        reasoning = reasoning if isinstance(reasoning, str) and reasoning else None
        content = message["content"]
        if not content.strip():
            raise ValueError("LLM endpoint returned no final answer")
        usage = payload.get("usage")
        usage = usage if isinstance(usage, dict) else {}
        reported_model = payload.get("model")
        response_id = payload.get("id")
        return LlmResponse(
            text=content,
            model=reported_model if isinstance(reported_model, str) else request.model,
            request_id=request.request_id,
            prompt_sha256=request.prompt_sha256,
            effective_sha256=request.effective_sha256,
            parameters=request.parameters,
            input_tokens=_token_count(usage.get("prompt_tokens")),
            output_tokens=_token_count(usage.get("completion_tokens")),
            latency_ms=(time.monotonic() - started) * 1000,
            response_id=response_id
            if isinstance(response_id, str)
            else request.request_id,
            thinking=reasoning,
        )

    def _failure(
        self,
        request: LlmRequest,
        message: str,
        started: float,
        *,
        retryable: bool = True,
        payload: dict[str, object] | None = None,
    ) -> LlmResponse:
        usage = (payload or {}).get("usage")
        usage = usage if isinstance(usage, dict) else {}
        code = "LLM_TRUNCATED" if message == _TRUNCATED else "LLM_ENDPOINT"
        return LlmResponse(
            text="",
            model=request.model,
            request_id=request.request_id,
            prompt_sha256=request.prompt_sha256,
            effective_sha256=request.effective_sha256,
            parameters=request.parameters,
            latency_ms=(time.monotonic() - started) * 1000,
            input_tokens=_token_count(usage.get("prompt_tokens")),
            output_tokens=_token_count(usage.get("completion_tokens")),
            error=LlmError(code, message, retryable=retryable),
        )


def _token_count(value: object) -> int | None:
    return value if type(value) is int and value >= 0 else None
