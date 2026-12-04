"""Tests for provider-backed, non-executing LLaMEA proposal generation."""

import pytest

from mohh.infrastructure.llm import MockProvider, ReplayProvider
from mohh.infrastructure.llm_contracts import LlmResponse
from mohh.search.llamea import LlmProposalGenerator


def test_provider_generator_renders_parses_and_records_request():
    provider = MockProvider(LlmResponse("candidate-2", "mock"))
    generate = LlmProposalGenerator(
        provider,
        "mock",
        render=lambda candidate: f"improve:{candidate}",
        parse=lambda text: text.upper(),
    )

    assert generate("candidate-1", 0) == "CANDIDATE-2"
    assert provider.request_records[0].prompt_sha256
    assert provider.request_records[0].request_id == "llamea-0"


def test_provider_generator_supports_verified_replay():
    provider = ReplayProvider((LlmResponse("candidate-2", "mock"),))
    generate = LlmProposalGenerator(
        provider, "mock", str, lambda text: text, request_id_prefix="replay"
    )

    assert generate("candidate-1", 0) == "candidate-2"


def test_provider_generator_rejects_missing_identity_configuration():
    provider = MockProvider(LlmResponse("candidate", "mock"))
    with pytest.raises(ValueError, match="model"):
        LlmProposalGenerator(provider, "", str, lambda text: text)
