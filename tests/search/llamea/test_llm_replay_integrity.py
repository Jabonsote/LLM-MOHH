"""Independent integrity tests for replay requests and recorded usage."""

import pytest

from mohh.infrastructure.llm import ReplayProvider
from mohh.infrastructure.llm_contracts import LlmRequest, LlmResponse
from mohh.infrastructure.llm_usage import CostUsage


def _bound_response(request: LlmRequest, text: str, **changes: object) -> LlmResponse:
    return LlmResponse(
        text,
        str(changes.pop("model", request.model)),
        request_id=str(changes.pop("request_id", request.request_id)),
        prompt_sha256=request.prompt_sha256,
        effective_sha256=str(changes.pop("effective_sha256", request.effective_sha256)),
        parameters=request.parameters,
        **changes,
    )


def test_replay_binds_prompt_model_parameters_and_request_identity():
    expected = LlmRequest(
        "prompt A",
        "model-A",
        "request-A",
        (("temperature", 0.2),),
    )
    response = _bound_response(expected, "answer")
    mismatches = (
        LlmRequest("prompt B", "model-A", "request-A", expected.parameters),
        LlmRequest("prompt A", "model-B", "request-A", expected.parameters),
        LlmRequest("prompt A", "model-A", "request-A", (("temperature", 0.8),)),
        LlmRequest("prompt A", "model-A", "request-B", expected.parameters),
    )

    for request in mismatches:
        provider = ReplayProvider((response,))
        initial = provider.snapshot_state()
        with pytest.raises(ValueError):
            provider.complete(request)
        assert provider.snapshot_state() == initial


def test_replay_requires_responses_in_request_order():
    first = LlmRequest("first", "model", "request-1")
    second = LlmRequest("second", "model", "request-2")
    provider = ReplayProvider(
        (_bound_response(first, "answer-1"), _bound_response(second, "answer-2"))
    )

    with pytest.raises(ValueError, match="identity"):
        provider.complete(second)
    assert provider.snapshot_state()["index"] == 0
    assert provider.complete(first).text == "answer-1"
    assert provider.complete(second).text == "answer-2"


def test_replay_does_not_consume_cursor_when_prompt_validation_fails():
    expected = LlmRequest("recorded prompt", "model", "recorded-id")
    provider = ReplayProvider((_bound_response(expected, "answer"),))
    initial = provider.snapshot_state()

    with pytest.raises(ValueError, match="identity"):
        provider.complete(LlmRequest("different prompt", "model", "other-id"))

    assert provider.snapshot_state() == initial
    assert provider.complete(expected).text == "answer"


def test_replay_records_unknown_usage_as_unknown_and_zero_as_zero():
    request = LlmRequest("prompt", "model", "usage-id")
    provider = ReplayProvider(
        (
            _bound_response(request, "unknown"),
            _bound_response(
                request,
                "zero",
                tokens=0,
                input_tokens=0,
                output_tokens=0,
                latency_ms=0,
                cost=CostUsage(0, "USD", "provider_reported"),
            ),
        )
    )

    provider.complete(request)
    provider.complete(request)

    unknown, zero = provider.attempt_records
    assert (unknown.input_tokens, unknown.output_tokens, unknown.cost) == (
        None,
        None,
        None,
    )
    assert (zero.input_tokens, zero.output_tokens, zero.cost) == (
        0,
        0,
        CostUsage(0, "USD", "provider_reported"),
    )


@pytest.mark.parametrize(
    ("first_basis", "second_basis"),
    (("estimated", "provider_reported"), ("provider_reported", "invoiced")),
)
def test_replay_corpus_and_checkpoint_identity_include_cost_basis(
    first_basis: str, second_basis: str
):
    first_request = LlmRequest("prompt", "model", "cost-id")
    first = ReplayProvider(
        (
            _bound_response(
                first_request,
                "answer",
                cost=CostUsage(0.25, "USD", first_basis),
            ),
        )
    )
    checkpoint = first.snapshot_state()
    second = ReplayProvider(
        (
            _bound_response(
                first_request,
                "answer",
                cost=CostUsage(0.25, "USD", second_basis),
            ),
        )
    )

    assert checkpoint["responses_sha256"] != second.snapshot_state()["responses_sha256"]
    with pytest.raises(ValueError, match="does not match"):
        second.restore_state(checkpoint)
    assert second.snapshot_state()["index"] == 0
