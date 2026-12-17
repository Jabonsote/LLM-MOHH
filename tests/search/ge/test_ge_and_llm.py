"""Contract tests for GE state transitions and LLM test doubles."""

import numpy as np
import pytest

from mohh.grammar import parse_bnf
from mohh.infrastructure.llm import (
    LlmError,
    LlmProviderError,
    LlmRequest,
    LlmResponse,
    MockProvider,
    ReplayProvider,
)
from mohh.infrastructure.llm_contracts import LlmAttemptRecord, LlmRequestRecord
from mohh.infrastructure.llm_usage import CostUsage
from mohh.search.ge import Individual, initialize, replace, tournament, tournament_pair


def test_ge_initialization_selection_and_replacement():
    grammar = parse_bnf("<start> ::= cx | pmx | ox")
    parents = initialize(
        grammar,
        size=4,
        genome_length=2,
        rng=np.random.default_rng(4),
        reject_duplicate_phenotypes=False,
    )
    parents = tuple(
        Individual(item.genome, item.mapping, float(index))
        for index, item in enumerate(parents)
    )
    winner = tournament(parents, size=2, rng=np.random.default_rng(5))
    assert winner.fitness is not None
    child = Individual(parents[0].genome, parents[0].mapping, 0.5)
    result = replace(parents, (child,))
    assert len(result) == 4
    assert any(item.fitness == 0.5 for item in result)


def test_llm_records_reject_invalid_identity_and_attempt_fields():
    with pytest.raises(ValueError, match="record id"):
        LlmRequestRecord("", "model", "0" * 64, "1" * 64, ())
    with pytest.raises(ValueError, match="hashes"):
        LlmRequestRecord("request", "model", "bad", "1" * 64, ())
    with pytest.raises(ValueError, match="prompt hash"):
        LlmRequestRecord("request", "model", "0" * 64, "1" * 64, (), "prompt")
    with pytest.raises(ValueError, match="ordinal"):
        LlmAttemptRecord("request", "attempt", -1, "completed", None, None, None, None)
    with pytest.raises(ValueError, match="status"):
        LlmAttemptRecord("request", "attempt", 0, "", None, None, None, None)


def test_ge_core_rejects_invalid_population_operations():
    grammar = parse_bnf("<start> ::= cx")
    with pytest.raises(ValueError, match="positive"):
        initialize(grammar, size=0, genome_length=2, rng=np.random.default_rng(1))
    population = initialize(
        grammar,
        size=2,
        genome_length=2,
        rng=np.random.default_rng(1),
        reject_duplicate_phenotypes=False,
    )
    with pytest.raises(ValueError, match="tournament"):
        tournament(population, size=0, rng=np.random.default_rng(1))
    with pytest.raises(ValueError, match="children"):
        replace(population, (population[0], population[1], population[0]))


def test_individual_rejects_mismatched_mapping():
    grammar = parse_bnf("<start> ::= cx")
    individual = initialize(
        grammar,
        size=1,
        genome_length=2,
        rng=np.random.default_rng(1),
        reject_duplicate_phenotypes=False,
    )[0]
    with pytest.raises(ValueError, match="must match"):
        Individual((0, 0), individual.mapping)


def test_ge_tournament_requires_evaluated_candidates():
    grammar = parse_bnf("<start> ::= cx")
    population = initialize(
        grammar,
        size=2,
        genome_length=2,
        rng=np.random.default_rng(1),
        reject_duplicate_phenotypes=False,
    )
    with pytest.raises(ValueError, match="evaluated"):
        tournament(population, size=1, rng=np.random.default_rng(1))


def test_ge_tournament_pair_stays_finite_when_tournament_covers_population():
    grammar = parse_bnf("<start> ::= cx")
    population = tuple(
        Individual(item.genome, item.mapping, float(index), candidate_id=f"p-{index}")
        for index, item in enumerate(
            initialize(
                grammar,
                size=2,
                genome_length=2,
                rng=np.random.default_rng(1),
                reject_duplicate_phenotypes=False,
            )
        )
    )
    first, second = tournament_pair(
        population, size=2, rng=np.random.default_rng(2)
    )
    assert first.candidate_id != second.candidate_id


def test_morales_tournament_pair_redraws_on_the_full_population():
    grammar = parse_bnf("<start> ::= cx")
    base = initialize(
        grammar,
        size=4,
        genome_length=2,
        rng=np.random.default_rng(1),
        reject_duplicate_phenotypes=False,
    )
    population = tuple(
        Individual(item.genome, item.mapping, float(index), candidate_id=f"p-{index}")
        for index, item in enumerate(base)
    )

    class FixedRng:
        draws = iter((1, 1, 0))

        def choice(self, _n, size, replace=False):
            assert size == 1 and not replace
            return np.array([next(self.draws)])

    first, second = tournament_pair(
        population,
        size=1,
        rng=FixedRng(),
        variation_profile="morales-operator-distributions-v1",
    )
    assert (first.candidate_id, second.candidate_id) == ("p-1", "p-0")


def test_replay_provider_is_finite_and_model_bound():
    request = LlmRequest("prompt", "test", request_id="replay-0")
    provider = ReplayProvider((_replay_response(request, "<start>", tokens=2),))
    assert provider.complete(request).text == "<start>"
    with pytest.raises(RuntimeError, match="exhausted"):
        provider.complete(request)


def test_replay_rejects_prompt_without_consuming_response():
    request = LlmRequest("expected", "test", request_id="replay-0")
    response = _replay_response(request, "<start>")
    provider = ReplayProvider((response,))
    with pytest.raises(ValueError, match="prompt"):
        provider.complete(LlmRequest("wrong", "test", request_id="replay-0"))
    assert provider._index == 0


def test_replay_rejects_generation_parameters_without_consuming_response():
    request = LlmRequest(
        "expected", "test", request_id="replay-0", parameters=(("temperature", "0"),)
    )
    recorded = LlmRequest(
        "expected", "test", request_id="replay-0", parameters=(("temperature", "1"),)
    )
    response = _replay_response(recorded, "<start>")
    provider = ReplayProvider((response,))
    with pytest.raises(ValueError, match="parameters"):
        provider.complete(request)
    assert provider._index == 0


@pytest.mark.parametrize(
    ("model", "response_id", "message"),
    [
        ("other-model", "replay-0", "model"),
        ("test", "other", "identity"),
    ],
)
def test_replay_rejects_response_identity_mismatches(model, response_id, message):
    expected = LlmRequest("prompt", "test", request_id="replay-0")
    response = _replay_response(
        expected, "<start>", model=model, request_id=response_id
    )
    provider = ReplayProvider((response,))
    with pytest.raises(ValueError, match=message):
        provider.complete(expected)
    assert provider._index == 0


def test_mock_records_optional_usage_latency_and_request():
    provider = MockProvider(
        LlmResponse(
            "<start>",
            "test",
            input_tokens=7,
            output_tokens=3,
            latency_ms=12.5,
            response_id="response-0",
        )
    )
    request = LlmRequest("prompt", "test", request_id="request-0")

    assert provider.complete(request).text == "<start>"
    assert provider.request_records[0].prompt_sha256 == request.prompt_sha256
    assert provider.request_records[0].effective_sha256 == request.effective_sha256
    assert provider.request_records[0].prompt == request.prompt
    attempt = provider.attempt_records[0]
    assert attempt.status == "completed"
    assert attempt.input_tokens == 7
    assert attempt.output_tokens == 3
    assert attempt.latency_ms == 12.5
    assert attempt.response_id == "response-0"


def test_llm_usage_preserves_unknown_values_separately_from_reported_zero():
    request = LlmRequest("prompt", "test", request_id="usage-0")
    unknown = MockProvider(LlmResponse("unknown", "test"))
    zero = MockProvider(
        LlmResponse(
            "zero",
            "test",
            input_tokens=0,
            output_tokens=0,
            latency_ms=0,
            cost=CostUsage(0, " usd ", "provider_reported"),
        )
    )

    unknown.complete(request)
    zero.complete(request)

    unknown_attempt = unknown.attempt_records[0]
    zero_attempt = zero.attempt_records[0]
    assert unknown_attempt.input_tokens is None
    assert unknown_attempt.output_tokens is None
    assert unknown_attempt.latency_ms is None
    assert unknown_attempt.cost is None
    assert zero_attempt.input_tokens == 0
    assert zero_attempt.output_tokens == 0
    assert zero_attempt.latency_ms == 0
    assert zero_attempt.cost == CostUsage(0, "USD", "provider_reported")


def test_replay_corpus_identity_includes_reported_cost():
    free = ReplayProvider((LlmResponse("answer", "test"),))
    billed = ReplayProvider(
        (LlmResponse("answer", "test", cost=CostUsage(0.01, "USD", "estimated")),)
    )

    assert (
        free.snapshot_state()["responses_sha256"]
        != billed.snapshot_state()["responses_sha256"]
    )


def test_replay_checkpoint_binds_cost_basis_without_advancing_cursor():
    response = LlmResponse("answer", "test", cost=CostUsage(0.01, "USD", "estimated"))
    estimated = ReplayProvider((response,))
    checkpoint = estimated.snapshot_state()
    reported = ReplayProvider(
        (
            LlmResponse(
                "answer",
                "test",
                cost=CostUsage(0.01, "USD", "provider_reported"),
            ),
        )
    )

    with pytest.raises(ValueError, match="does not match"):
        reported.restore_state(checkpoint)

    assert reported.snapshot_state()["index"] == 0
    assert estimated.snapshot_state() == checkpoint


def test_replay_checkpoint_binds_cost_currency():
    usd = ReplayProvider(
        (LlmResponse("answer", "test", cost=CostUsage(0.01, "USD", "estimated")),)
    )
    eur = ReplayProvider(
        (LlmResponse("answer", "test", cost=CostUsage(0.01, "EUR", "estimated")),)
    )

    with pytest.raises(ValueError, match="does not match"):
        eur.restore_state(usd.snapshot_state())

    assert eur.snapshot_state()["index"] == 0


def test_replay_order_mismatch_does_not_consume_response():
    first = LlmRequest("first", "test", request_id="ordered-0")
    second = LlmRequest("second", "test", request_id="ordered-1")
    provider = ReplayProvider(
        (
            _replay_response(second, "second-response"),
            _replay_response(first, "first-response"),
        )
    )

    with pytest.raises(ValueError, match="identity"):
        provider.complete(first)

    assert provider.snapshot_state()["index"] == 0
    assert provider.complete(second).text == "second-response"
    assert provider.snapshot_state()["index"] == 1


def test_replay_preserves_unknown_response_usage_as_unknown():
    request = LlmRequest("prompt", "test", request_id="unknown-usage")
    provider = ReplayProvider((_replay_response(request, "answer"),))

    response = provider.complete(request)

    assert response.tokens is None
    assert response.input_tokens is None
    assert response.output_tokens is None
    assert response.latency_ms is None
    assert response.cost is None
    attempt = provider.attempt_records[0]
    assert attempt.input_tokens is None
    assert attempt.output_tokens is None
    assert attempt.latency_ms is None
    assert attempt.cost is None


def test_llm_contracts_reject_invalid_usage_and_latency():
    with pytest.raises(ValueError, match="token"):
        LlmResponse("text", "test", input_tokens=-1)
    with pytest.raises(ValueError, match="latency"):
        LlmResponse("text", "test", latency_ms=float("nan"))
    with pytest.raises(ValueError, match="token"):
        LlmResponse("text", "test", input_tokens=True)
    with pytest.raises(ValueError, match="cost"):
        CostUsage(float("nan"), "USD", "estimated")
    with pytest.raises(ValueError, match="currency"):
        CostUsage(0, " ", "estimated")
    with pytest.raises(ValueError, match="currency"):
        CostUsage(0, "US1", "estimated")
    with pytest.raises(ValueError, match="basis"):
        CostUsage(0, "USD", "unknown")


@pytest.mark.parametrize(
    "factory",
    (
        lambda: LlmError("code", ""),
        lambda: LlmError("code", "message", retryable="yes"),
        lambda: LlmRequest("", "test"),
        lambda: LlmRequest(" ", "test"),
        lambda: LlmRequest("prompt", " "),
        lambda: LlmRequest("prompt", "test", request_id=" "),
        lambda: LlmResponse(1, "test"),
        lambda: LlmResponse("text", " "),
        lambda: LlmResponse("text", "test", tokens=-1),
        lambda: LlmResponse("text", "test", error="failure"),
        lambda: LlmResponse("text", "test", latency_ms=float("inf")),
    ),
)
def test_llm_contracts_reject_invalid_field_values(factory):
    with pytest.raises(ValueError):
        factory()


@pytest.mark.parametrize(
    "factory",
    (
        lambda: LlmRequest("prompt", "test", request_id=None),
        lambda: LlmResponse("text", "test", response_id=" "),
        lambda: LlmError("", "message"),
    ),
)
def test_llm_contracts_reject_invalid_identity_and_error_fields(factory):
    with pytest.raises(ValueError):
        factory()


def test_llm_response_rejects_malformed_request_hashes():
    with pytest.raises(ValueError, match="SHA-256"):
        LlmResponse("text", "test", prompt_sha256="not-a-hash")


def test_mock_rejects_response_for_a_different_request_model_without_returning_it():
    provider = MockProvider(LlmResponse("text", "other"))

    with pytest.raises(ValueError, match="model"):
        provider.complete(LlmRequest("prompt", "test"))

    assert provider.attempt_records[0].status == "rejected"
    assert provider.attempt_records[0].error is not None


def test_replay_requires_an_immutable_response_sequence():
    with pytest.raises(TypeError, match="tuple"):
        ReplayProvider([LlmResponse("text", "test")])


def test_replay_rejects_response_hash_without_consuming_it():
    request = LlmRequest("prompt", "test", request_id="replay-0")
    response = _replay_response(request, "text", effective_sha256="0" * 64)
    provider = ReplayProvider((response,))
    with pytest.raises(ValueError, match="hash"):
        provider.complete(request)

    assert provider._index == 0


def test_replay_rejects_unbound_response_without_consuming_it():
    provider = ReplayProvider((LlmResponse("text", "test"),))
    request = LlmRequest("prompt", "test", request_id="replay-0")

    with pytest.raises(ValueError, match="not bound"):
        provider.complete(request)

    assert provider._index == 0


def test_replay_requires_request_identity():
    provider = ReplayProvider((LlmResponse("text", "test"),))

    with pytest.raises(ValueError, match="explicit request identity"):
        provider.complete(LlmRequest("prompt", "test"))


@pytest.mark.parametrize(
    "parameters",
    ((("temperature", "0"), ("temperature", "1")), (("temperature", ""),)),
)
def test_llm_contracts_reject_ambiguous_parameters(parameters):
    with pytest.raises(ValueError, match="parameters"):
        LlmRequest("prompt", "test", parameters=parameters)


def test_llm_contracts_accept_typed_generation_parameters():
    request = LlmRequest(
        "prompt",
        "test",
        parameters=(("temperature", 0.2), ("top_p", 0.9), ("seed", 42)),
    )
    assert request.effective_sha256


def test_llm_contracts_reject_non_finite_generation_parameters():
    with pytest.raises(ValueError, match="JSON scalar"):
        LlmRequest("prompt", "test", parameters=(("temperature", float("nan")),))


def test_effective_request_identity_changes_with_parameters():
    first = LlmRequest("prompt", "test", parameters=(("temperature", "0"),))
    second = LlmRequest("prompt", "test", parameters=(("temperature", "1"),))
    assert first.effective_sha256 != second.effective_sha256


def test_request_record_validates_effective_hash_when_prompt_is_retained():
    request = LlmRequest("prompt", "test", request_id="request-1")
    record = LlmRequestRecord(
        request.request_id,
        request.model,
        request.prompt_sha256,
        request.effective_sha256,
        request.parameters,
        request.prompt,
    )
    assert record.effective_sha256 == request.effective_sha256
    with pytest.raises(ValueError, match="effective hash"):
        LlmRequestRecord(
            request.request_id,
            request.model,
            request.prompt_sha256,
            "0" * 64,
            request.parameters,
            request.prompt,
        )


def test_replay_rejected_attempt_is_recorded_without_advancing():
    request = LlmRequest("expected", "test", request_id="replay-0")
    response = _replay_response(request, "<start>")
    provider = ReplayProvider((response,))

    with pytest.raises(ValueError, match="prompt"):
        provider.complete(LlmRequest("wrong", "test", request_id="replay-0"))

    assert provider._index == 0
    assert provider.attempt_records[0].status == "rejected"
    assert provider.attempt_records[0].error is not None


def test_replay_records_provider_error_after_validating_request():
    request = LlmRequest("prompt", "test", request_id="replay-0")
    response = _replay_response(
        request,
        "",
        error=LlmError("RATE_LIMIT", "temporary failure", retryable=True),
    )
    provider = ReplayProvider((response,))

    with pytest.raises(LlmProviderError, match="RATE_LIMIT"):
        provider.complete(request)

    assert provider._index == 1
    attempt = provider.attempt_records[0]
    assert attempt.status == "error"
    assert attempt.error is not None
    assert attempt.error.retryable is True


def test_replay_keeps_logical_request_across_recorded_retries():
    request = LlmRequest("p", "test", request_id="replay-0")
    response = _replay_response(request, "ok")
    provider = ReplayProvider((response, response))

    provider.complete(request)
    provider.complete(request)

    assert len(provider.request_records) == 1
    assert len(provider.attempt_records) == 2
    assert tuple(attempt.ordinal for attempt in provider.attempt_records) == (0, 1)


def _replay_response(request, text, **changes):
    return LlmResponse(
        text,
        changes.pop("model", request.model),
        request_id=changes.pop("request_id", request.request_id),
        prompt_sha256=request.prompt_sha256,
        effective_sha256=changes.pop("effective_sha256", request.effective_sha256),
        parameters=request.parameters,
        **changes,
    )


def test_recording_rejects_request_identity_collisions():
    provider = MockProvider(LlmResponse("ok", "test"))
    provider.complete(LlmRequest("first", "test", request_id="request-1"))
    with pytest.raises(ValueError, match="reused"):
        provider.complete(LlmRequest("second", "test", request_id="request-1"))
