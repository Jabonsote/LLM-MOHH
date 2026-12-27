"""Provider request dispatch and error translation for LLM proposals."""

from collections.abc import Callable

from mohh.infrastructure.llm_contracts import LlmProvider, LlmRequest, LlmResponse
from mohh.infrastructure.llm_replay import (
    LlmProviderError,
    validate_response_identity,
)
from mohh.search.llamea.errors import InvalidProposalError, ProbeFailure


def dispatch_request(
    request: LlmRequest,
    provider: LlmProvider,
    validate: Callable[[str], object] | None,
    parse: Callable[[str], object],
) -> object:
    """Complete one request and translate every failure into a proposal error."""
    try:
        response = provider.complete(request)
    except LlmProviderError as error:
        raise InvalidProposalError(
            "provider",
            error.error.code,
            request.request_id,
            response_received=error.response_received,
            retryable=error.error.retryable,
        ) from error
    except (ConnectionError, OSError, TimeoutError) as error:
        raise InvalidProposalError(
            "provider",
            type(error).__name__,
            request.request_id,
            response_received=False,
            retryable=True,
        ) from error
    try:
        _validate_effective_response(request, response)
    except ValueError as error:
        raise InvalidProposalError(
            "provider",
            f"ResponseIdentityMismatch: {error}",
            request.request_id,
            response_received=True,
            retryable=False,
        ) from error
    if validate is not None:
        try:
            validate(response.text)
        except (ValueError, SyntaxError) as error:
            raise InvalidProposalError(
                "validation",
                type(error).__name__,
                request.request_id,
                response_received=True,
            ) from error
    try:
        return parse(response.text)
    except ProbeFailure as error:
        raise InvalidProposalError(
            "validation",
            error.cause_type,
            request.request_id,
            response_received=True,
            retryable=True,
        ) from error
    except (ValueError, SyntaxError) as error:
        raise InvalidProposalError(
            "parsing",
            type(error).__name__,
            request.request_id,
            response_received=True,
        ) from error


def _validate_effective_response(request: LlmRequest, response: LlmResponse) -> None:
    """Reject response identity fields that conflict with the effective request."""
    if response.model != request.model:
        raise ValueError("response model does not match request")
    validate_response_identity(request, response, "provider")
