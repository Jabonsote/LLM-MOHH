"""Contract tests for GE state transitions and LLM test doubles."""

import numpy as np
import pytest

from mohh.grammar import parse_bnf
from mohh.infrastructure.llm import LlmRequest, LlmResponse, ReplayProvider
from mohh.search.ge import Individual, initialize, replace, tournament


def test_ge_initialization_selection_and_replacement():
    grammar = parse_bnf("<start> ::= cx | pmx | ox")
    parents = initialize(grammar, size=4, genome_length=2, rng=np.random.default_rng(4))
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


def test_replay_provider_is_finite_and_model_bound():
    provider = ReplayProvider((LlmResponse("<start>", "test", 2),))
    assert provider.complete(LlmRequest("prompt", "test")).text == "<start>"
    with pytest.raises(RuntimeError, match="exhausted"):
        provider.complete(LlmRequest("prompt", "test"))


def test_replay_rejects_prompt_without_consuming_response():
    request = LlmRequest("expected", "test", request_id="replay-0")
    response = LlmResponse("<start>", "test", prompt_sha256=request.prompt_sha256)
    provider = ReplayProvider((response,))
    with pytest.raises(ValueError, match="prompt"):
        provider.complete(LlmRequest("wrong", "test", request_id="replay-0"))
    assert provider._index == 0


def test_replay_rejects_generation_parameters_without_consuming_response():
    request = LlmRequest(
        "expected", "test", request_id="replay-0", parameters=(("temperature", "0"),)
    )
    response = LlmResponse("<start>", "test", parameters=(("temperature", "1"),))
    provider = ReplayProvider((response,))
    with pytest.raises(ValueError, match="parameters"):
        provider.complete(request)
    assert provider._index == 0
