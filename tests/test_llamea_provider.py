"""Tests for provider-backed, non-executing LLaMEA proposal generation."""

import pytest

from mohh.infrastructure.checkpoints import (
    CheckpointIdentity,
    load_llamea_checkpoint,
    save_llamea_checkpoint,
)
from mohh.infrastructure.llm import MockProvider, ReplayProvider
from mohh.infrastructure.llm_contracts import LlmRequest, LlmResponse
from mohh.search.llamea import (
    LLaMEAConfig,
    LlmGenerationConfig,
    LlmProposalGenerator,
    build_proposal_generator,
    run_llamea,
)
from mohh.search.llamea.errors import InvalidProposalError
from mohh.search.llamea.feedback import FeedbackArtifact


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


def test_parser_failure_retains_safe_request_identity_without_candidate_score():
    provider = MockProvider(LlmResponse("not-an-integer", "mock"))
    generator = LlmProposalGenerator(
        provider,
        "mock",
        render=str,
        parse=int,
        configuration_id="parser-failure-v1",
    )

    with pytest.raises(InvalidProposalError) as captured:
        generator("parent", 0)

    assert captured.value.stage == "parsing"
    assert captured.value.cause_type == "ValueError"
    assert captured.value.request_id == "llamea-0"
    assert captured.value.response_received
    assert len(provider.attempt_records) == 1


def test_provider_generator_sends_effective_generation_parameters():
    provider = MockProvider(LlmResponse("candidate-2", "mock"))
    generator = LlmProposalGenerator(
        provider,
        "mock",
        str,
        str,
        parameters=(("temperature", 0.2),),
    )

    generator("candidate-1", 0)

    assert provider.request_records[0].parameters == (("temperature", 0.2),)


def test_provider_generator_supports_verified_replay():
    request = LlmRequest("candidate-1", "mock", request_id="replay-0")
    response = LlmResponse(
        "candidate-2",
        "mock",
        request_id=request.request_id,
        prompt_sha256=request.prompt_sha256,
        effective_sha256=request.effective_sha256,
        parameters=request.parameters,
    )
    provider = ReplayProvider((response,))
    generate = LlmProposalGenerator(
        provider, "mock", str, lambda text: text, request_id_prefix="replay"
    )

    assert generate("candidate-1", 0) == "candidate-2"


def test_generator_checkpoint_resumes_matching_replay_position():
    requests = (
        LlmRequest("candidate-1", "mock", request_id="resume-0"),
        LlmRequest("candidate-2", "mock", request_id="resume-1"),
    )
    responses = tuple(
        LlmResponse(
            f"proposal-{index}",
            "mock",
            request_id=request.request_id,
            prompt_sha256=request.prompt_sha256,
            effective_sha256=request.effective_sha256,
            parameters=request.parameters,
        )
        for index, request in enumerate(requests)
    )
    generator = LlmProposalGenerator(
        ReplayProvider(responses),
        "mock",
        str,
        str,
        request_id_prefix="resume",
        configuration_id="prompt-template-v1",
    )
    assert generator("candidate-1", 0) == "proposal-0"
    state = generator.snapshot_state()

    resumed = LlmProposalGenerator(
        ReplayProvider(responses),
        "mock",
        str,
        str,
        request_id_prefix="resume",
        configuration_id="prompt-template-v1",
    )
    resumed.restore_state(state)
    assert resumed("candidate-2", 1) == "proposal-1"
    assert resumed.requests_used == 2

    incompatible = LlmProposalGenerator(
        ReplayProvider((responses[0], LlmResponse("different", "mock"))),
        "mock",
        str,
        str,
        request_id_prefix="resume",
        configuration_id="prompt-template-v1",
    )
    with pytest.raises(ValueError, match="provider state"):
        incompatible.restore_state(state)


def test_generator_checkpoint_rejects_changed_prompt_configuration_before_restore():
    request = LlmRequest("candidate", "mock", request_id="identity-0")
    response = LlmResponse(
        "proposal",
        "mock",
        request_id=request.request_id,
        prompt_sha256=request.prompt_sha256,
        effective_sha256=request.effective_sha256,
        parameters=request.parameters,
    )
    responses = (response,)
    source_provider = ReplayProvider(responses)
    source = LlmProposalGenerator(
        source_provider,
        "mock",
        str,
        str,
        request_id_prefix="identity",
        configuration_id="prompt-v1",
    )
    source("candidate", 0)
    checkpoint = source.snapshot_state()

    target_provider = ReplayProvider(responses)
    target = LlmProposalGenerator(
        target_provider,
        "mock",
        lambda candidate: f"changed:{candidate}",
        str,
        request_id_prefix="identity",
        configuration_id="prompt-v2",
    )
    before = target.snapshot_state()
    with pytest.raises(ValueError, match="does not match"):
        target.restore_state(checkpoint)

    assert target.snapshot_state() == before
    assert target_provider.snapshot_state()["index"] == 0


def test_generator_checkpoint_rejects_changed_parameters_before_restore():
    source = LlmProposalGenerator(
        MockProvider(LlmResponse("unused", "mock")),
        "mock",
        str,
        str,
        configuration_id="sampling-v1",
        parameters=(("temperature", 0.2),),
    )
    checkpoint = source.snapshot_state()
    target = LlmProposalGenerator(
        MockProvider(LlmResponse("unused", "mock")),
        "mock",
        str,
        str,
        configuration_id="sampling-v1",
        parameters=(("temperature", 0.7),),
    )

    with pytest.raises(ValueError, match="does not match"):
        target.restore_state(checkpoint)
    assert target.requests_used == 0


def test_replay_checkpoint_rejects_invalid_cursor_without_mutation():
    request = LlmRequest("prompt", "mock", request_id="cursor-0")
    response = LlmResponse(
        "candidate",
        "mock",
        request_id=request.request_id,
        prompt_sha256=request.prompt_sha256,
        effective_sha256=request.effective_sha256,
        parameters=request.parameters,
    )
    provider = ReplayProvider((response,))
    invalid = {**provider.snapshot_state(), "index": 2}
    with pytest.raises(ValueError, match="does not match"):
        provider.restore_state(invalid)
    assert provider.snapshot_state()["index"] == 0


def test_llamea_json_checkpoint_resumes_replay_provider(tmp_path):
    requests = (
        LlmRequest("5", "mock", request_id="search-0"),
        LlmRequest("4", "mock", request_id="search-1"),
    )
    responses = tuple(
        LlmResponse(
            str(4 - index),
            "mock",
            request_id=request.request_id,
            prompt_sha256=request.prompt_sha256,
            effective_sha256=request.effective_sha256,
            parameters=request.parameters,
        )
        for index, request in enumerate(requests)
    )

    def generator():
        return LlmProposalGenerator(
            ReplayProvider(responses),
            "mock",
            str,
            int,
            request_id_prefix="search",
            configuration_id="prompt-template-v1",
        )

    kwargs = {
        "config": LLaMEAConfig(iterations=2),
        "evaluate_cohort": lambda cohort: tuple(
            float(item.candidate) for item in cohort
        ),
        "candidate_fingerprint": repr,
    }
    continuous = run_llamea(5, generate=generator(), **kwargs)
    partial = run_llamea(5, generate=generator(), max_new_iterations=1, **kwargs)
    identity = CheckpointIdentity("llm-replay", "protocol-1")
    checkpoint = tmp_path / "replay.json"
    assert partial.checkpoint_state is not None
    save_llamea_checkpoint(
        checkpoint,
        identity=identity,
        state=partial.checkpoint_state,
        encode_candidate=int,
    )
    _, state = load_llamea_checkpoint(
        checkpoint,
        expected_identity=identity,
        decode_candidate=int,
    )
    resumed = run_llamea(
        5,
        generate=generator(),
        resume_state=state,
        **kwargs,
    )
    assert resumed == continuous


def test_provider_generator_rejects_missing_identity_configuration():
    provider = MockProvider(LlmResponse("candidate", "mock"))
    with pytest.raises(ValueError, match="model"):
        LlmProposalGenerator(provider, "", str, lambda text: text)


def test_provider_generator_cannot_snapshot_without_configuration_identity():
    generator = LlmProposalGenerator(
        MockProvider(LlmResponse("candidate", "mock")), "mock", str, str
    )
    with pytest.raises(ValueError, match="configuration identity"):
        generator.snapshot_state()


def test_provider_generator_supports_explicit_feedback_in_llamea_contract():
    provider = MockProvider(LlmResponse("candidate-2", "mock"))
    generate = LlmProposalGenerator(
        provider,
        "mock",
        render=lambda candidate: f"base:{candidate}",
        parse=str,
        render_feedback=lambda candidate, feedback: (
            f"feedback:{candidate}:{feedback.context_id}"
        ),
    )
    feedback = FeedbackArtifact("ranking", "ctx-1", {"candidate-1": 1.0})
    assert generate.generate_with_feedback("candidate-1", 0, feedback) == "candidate-2"
    assert provider.request_records[0].prompt_sha256


def test_composed_generator_delivers_enabled_feedback_and_omits_disabled_scores():
    provider = MockProvider(LlmResponse("proposal", "mock"))
    generator = build_proposal_generator(
        LlmGenerationConfig("mock", "mock", max_requests=2),
        {"mock": lambda _config: provider},
        lambda candidate: str(candidate),
        str,
    )

    run_llamea(
        "incumbent",
        LLaMEAConfig(iterations=2),
        generate=generator,
        generate_with_feedback=generator.generate_with_feedback,
        feedback_factory=lambda *_: FeedbackArtifact(
            "ranking", "snapshot-1", {"incumbent": 2.5}
        ),
        evaluate_cohort=lambda cohort: tuple(1.0 for _ in cohort),
        candidate_fingerprint=str,
    )

    disabled_prompt = "incumbent"
    ranking_prompt = (
        "incumbent\n\nRanking feedback (lower is better): "
        '{"context_id":"snapshot-1","scores":{"incumbent":2.5}}'
    )
    assert [record.prompt_sha256 for record in provider.request_records] == [
        LlmRequest(disabled_prompt, "mock").prompt_sha256,
        LlmRequest(ranking_prompt, "mock").prompt_sha256,
    ]


def test_disabled_feedback_bypasses_custom_feedback_renderer():
    provider = MockProvider(LlmResponse("proposal", "mock"))
    rendered = []
    generator = build_proposal_generator(
        LlmGenerationConfig("mock", "mock"),
        {"mock": lambda _config: provider},
        str,
        str,
        render_feedback=lambda candidate, feedback: (
            rendered.append(feedback) or f"{candidate}:{dict(feedback.values)}"
        ),
    )

    generator.generate_with_feedback(
        "incumbent", 0, FeedbackArtifact("disabled", None, {}, "no cohort")
    )

    assert rendered == []
    assert (
        provider.request_records[0].prompt_sha256
        == LlmRequest("incumbent", "mock").prompt_sha256
    )


def test_provider_generator_enforces_request_budget():
    provider = MockProvider(LlmResponse("candidate", "mock"))
    generator = LlmProposalGenerator(
        provider, "mock", str, lambda text: text, max_requests=1
    )
    assert generator("parent", 0) == "candidate"
    assert generator.requests_used == 1
    with pytest.raises(RuntimeError, match="budget"):
        generator("parent", 1)


@pytest.mark.parametrize("value", (0, -1, True, 1.5))
def test_provider_generator_rejects_invalid_request_budget(value):
    with pytest.raises(ValueError, match="positive integer"):
        LlmProposalGenerator(
            MockProvider(LlmResponse("candidate", "mock")),
            "mock",
            str,
            lambda text: text,
            max_requests=value,
        )
