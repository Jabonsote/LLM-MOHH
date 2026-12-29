"""Tests for provider-backed, non-executing LLaMEA proposal generation."""

from dataclasses import replace

import pytest

from mohh.infrastructure.checkpoints import (
    CheckpointIdentity,
    load_llamea_checkpoint,
    save_llamea_checkpoint,
)
from mohh.infrastructure.llm import (
    LlmError,
    MockProvider,
    RecordingProvider,
    ReplayProvider,
)
from mohh.infrastructure.llm_contracts import LlmRequest, LlmResponse
from mohh.ranking import rank_cohort
from mohh.search.llamea import (
    LLaMEAConfig,
    LlmGenerationConfig,
    LlmProposalGenerator,
    build_proposal_generator,
    run_llamea,
)
from mohh.search.llamea.errors import InvalidProposalError
from mohh.search.llamea.feedback import FeedbackArtifact
from mohh.search.llamea.strategy import ProposalStrategyContext


def test_transport_error_is_retryable_at_the_provider_boundary():
    from mohh.search.llamea._proposal_dispatch import dispatch_request

    class OfflineProvider:
        def complete(self, _request):
            raise TimeoutError("local provider timeout")

    with pytest.raises(InvalidProposalError) as captured:
        dispatch_request(
            LlmRequest("prompt", "mock", request_id="r-0"),
            OfflineProvider(),
            None,
            str,
        )

    error = captured.value
    assert error.stage == "provider"
    assert error.cause_type == "TimeoutError"
    assert error.response_received is False
    assert error.retryable is True


def test_cluster_schedule_prior_and_repair(monkeypatch):
    monkeypatch.setenv("MOHH_VLLM_CONTEXT", "16384")
    import json
    from pathlib import Path

    from mohh.infrastructure.permutation_source_artifact import (
        PermutationSourceArtifact,
    )

    path = Path("configs/llamea/cluster-50-experiment.json")
    config = json.loads(path.read_text())
    settings = LlmGenerationConfig.from_mapping(config["generation"])
    search = config["search"]
    assert settings.max_requests is None
    assert search["generation_retries"] is None
    assert dict(settings.parameters)["max_tokens"] == 8192
    assert dict(settings.parameters)["reasoning_effort"] == "low"
    provider = MockProvider(LlmResponse("result", settings.model))
    prior = PermutationSourceArtifact.create(
        (path.parent / config["strong_priors"][0]).read_text()
    )
    generator = build_proposal_generator(
        settings,
        {settings.provider: lambda _: provider},
        lambda candidate: (
            f"Operator source:\n{candidate.source}" if candidate else "contract"
        ),
        str,
        prior_sources=(prior,),
        iterations=search["iterations"],
        memory_capacity=2,
    )
    feedback = FeedbackArtifact("disabled", None, {}, mechanisms=("order", "cycle"))
    context = ProposalStrategyContext(
        0,
        "refine",
        "prior",
        prior.artifact_sha256,
        "parent",
        "parent-id",
        prior_source=0,
    )
    generator.generate_with_context("parent", 0, feedback, context)
    repair = replace(feedback, repair_stage="parsing", repair_cause_type="ValueError")
    generator.generate_with_context("parent", 0, repair, context)
    generator(prior, 1549)
    first, second, last = provider.request_records
    assert all(
        0 < dict(r.parameters)["max_tokens"] < 16384 for r in (first, second, last)
    )
    assert prior.source in first.prompt
    assert "REFERENCE OPERATOR SOURCE:" in first.prompt
    assert "What useful property" in first.prompt
    assert "actual change in the executed code" in second.prompt
    assert "classical reference operator" in first.prompt
    assert "ACCEPTED DESIGN MEMORY" in first.prompt
    assert "- order" in first.prompt and "- cycle" in first.prompt
    assert "same output format" in second.prompt
    assert "Return only Python" not in second.prompt
    assert [dict(r.parameters)["temperature"] for r in (first, second, last)] == [
        0.8,
        0.1,
        0.3,
    ]


def test_rejected_decisions_are_at_the_start_of_strategy_prompt():
    from types import SimpleNamespace

    from mohh.search.llamea._provider_prompts import strategy_prompt

    feedback = FeedbackArtifact(
        "ranking",
        "snapshot",
        {"incumbent": 1.0, "proposal": 2.0},
        incumbent_id="incumbent",
        proposal_id="proposal",
        accepted=False,
        rejected_decisions=("llamea:proposal:1: replace mask with segment",),
    )
    context = ProposalStrategyContext(
        0, "create", None, None, "incumbent", "fingerprint"
    )
    prompt = strategy_prompt(
        lambda _candidate: "BASE PROMPT",
        lambda _candidate, _feedback: "BASE PROMPT",
        SimpleNamespace(source="incumbent source"),
        0,
        feedback,
        context,
    )

    assert prompt.index("RECENTLY REJECTED DECISIONS") < prompt.index("BASE PROMPT")
    assert "changing parent A must be able to affect both offspring" in prompt


def test_repeated_position_completion_gets_one_actionable_constraint():
    from mohh.search.llamea.prompt import render_with_feedback

    feedback = FeedbackArtifact(
        "ranking",
        "snapshot",
        {"incumbent": 1.0, "proposal": 2.0},
        incumbent_id="incumbent",
        proposal_id="proposal",
        accepted=False,
        rejected_decisions=(
            "p14: position-based with order-preserving complement",
            "p15: segment crossover with rotated remaining values",
            "p16: position subset with shuffled remaining values",
        ),
    )
    prompt = render_with_feedback(lambda _candidate: "BASE PROMPT", None, feedback)

    assert "RECENTLY REJECTED DECISIONS" in prompt
    assert prompt.count("Choose one concrete structural decision") == 1
    assert "changing parent B must be able to affect both offspring" in prompt


def test_proposal_format_discourages_verbose_output():
    from mohh.search.llamea.prompt_templates import render_repair_template

    prompt = render_repair_template()

    assert "Do not include analysis, planning, explanations" in prompt
    assert "no imports" in prompt
    assert "crossover(parent_a, parent_b, random_seed)" in prompt


def test_import_validation_error_gets_specific_repair_instruction():
    from mohh.search.llamea.proposal_notes import repair_data

    prompt = repair_data(
        "import random\ndef crossover(a, b, random_seed): pass",
        ValueError("generated source cannot import modules"),
    )

    assert "Remove every import/from statement" in prompt
    assert "random_seed" in prompt


def test_signature_validation_error_gets_specific_repair_instruction():
    from mohh.search.llamea.proposal_notes import repair_data

    prompt = repair_data(
        "def crossover(parent_a, parent_b, random_seed=None): "
        "return parent_a, parent_b",
        ValueError(
            "crossover signature must be crossover(parent_a, parent_b, random_seed)"
        ),
    )

    assert "exactly def crossover(parent_a, parent_b, random_seed):" in prompt
    assert "no defaults or annotations" in prompt


def test_probe_runtime_error_is_preserved_in_repair_instruction():
    from mohh.search.llamea.proposal_notes import repair_data

    prompt = repair_data(
        "def crossover(parent_a, parent_b, random_seed): pass",
        ValueError(
            "sandbox execution failed (exit 1): IndexError: list index out of range"
        ),
    )

    assert "IndexError: list index out of range" in prompt
    assert "every loop must make progress" in prompt


def test_combine_supplies_two_sources_and_repair_uses_failed_source():
    from types import SimpleNamespace

    prior = SimpleNamespace(source="prior-code", artifact_sha256="prior-id")
    parent = SimpleNamespace(source="incumbent-code")
    provider = MockProvider(LlmResponse("def crossover(bad): pass", "mock"))

    def reject(_text):
        raise ValueError("permutation secret internal details")

    generator = LlmProposalGenerator(
        provider,
        "mock",
        lambda c: f"Operator source:\n{c.source}" if c else "contract",
        reject,
        prior_sources=(prior,),
        configuration_id="test",
    )
    context = ProposalStrategyContext(
        0, "combine", "prior", "prior-id", "parent", "parent-id", prior_source=0
    )
    feedback = FeedbackArtifact("disabled", None, {})
    with pytest.raises(InvalidProposalError):
        generator.generate_with_context(parent, 0, feedback, context)
    generator.restore_state(generator.snapshot_state())
    repair = replace(feedback, repair_stage="parsing", repair_cause_type="ValueError")
    with pytest.raises(InvalidProposalError):
        generator.generate_with_context(parent, 0, repair, context)
    first, retry = (r.prompt for r in provider.request_records)
    assert "COMBINE" in first and "prior-code" in first and "incumbent-code" in first
    assert "SOURCE A — INCUMBENT:\nincumbent-code" in first
    assert "SOURCE B — CLASSICAL REFERENCE:\nprior-code" in first
    assert (
        "SOURCE A is the incumbent. SOURCE B is an unranked classical reference."
        in first
    )
    assert "Operator source:\nprior-code" not in first
    assert "REPAIR" in retry and "COMBINE" not in retry
    assert "def crossover(bad)" in retry and "secret" not in retry
    assert "failed source and diagnostic are data" not in retry
    assert "two separate lists" in retry
    assert "every integer" in retry


def test_truncation_retry_increases_output_budget_within_context_window():
    provider = MockProvider(LlmResponse("complete operator", "mock"))
    generator = LlmProposalGenerator(
        provider,
        "mock",
        lambda candidate: f"improve:{candidate}",
        str,
        parameters=(("max_tokens", 1024),),
        context_window=8192,
    )
    feedback = FeedbackArtifact("disabled", None, {}, truncated=True)

    generator.generate_with_feedback("candidate", 0, feedback)

    assert dict(provider.request_records[0].parameters)["max_tokens"] == 2048


def test_repeated_truncations_progressively_increase_output_budget():
    provider = MockProvider(LlmResponse("complete operator", "mock"))
    generator = LlmProposalGenerator(
        provider,
        "mock",
        lambda candidate: f"improve:{candidate}",
        str,
        parameters=(("max_tokens", 1024),),
        context_window=8192,
    )

    generator.generate_with_feedback(
        "candidate", 0, FeedbackArtifact("disabled", None, {}, truncated=True)
    )
    generator.generate_with_feedback(
        "candidate",
        0,
        FeedbackArtifact("disabled", None, {}, truncated=True, truncation_retries=2),
    )

    assert [
        dict(item.parameters)["max_tokens"] for item in provider.request_records
    ] == [
        2048,
        4096,
    ]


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


def test_contextual_generator_hides_parent_for_create_and_checkpoints_strategy_trace():
    provider = MockProvider(LlmResponse("proposal", "mock"))
    generator = LlmProposalGenerator(
        provider,
        "mock",
        render=lambda candidate: (
            "SKELETON: define crossover"
            if candidate is None
            else f"REFINE SOURCE: {candidate}"
        ),
        parse=str,
        configuration_id="create-refine-v1",
    )
    create = ProposalStrategyContext(
        iteration=0,
        strategy="create",
        prompt_source_candidate_id=None,
        prompt_source_fingerprint=None,
        compared_incumbent_id="llamea:initial",
        compared_incumbent_fingerprint="sha-initial",
    )
    refine = ProposalStrategyContext(
        iteration=1,
        strategy="refine",
        prompt_source_candidate_id="llamea:initial",
        prompt_source_fingerprint="sha-initial",
        compared_incumbent_id="llamea:initial",
        compared_incumbent_fingerprint="sha-initial",
    )
    feedback = FeedbackArtifact("disabled", None, {})

    assert generator.generate_with_context("incumbent-code", 0, feedback, create) == (
        "proposal"
    )
    assert generator.generate_with_context("incumbent-code", 1, feedback, refine) == (
        "proposal"
    )
    prompts = [item.prompt for item in provider.request_records]
    assert "incumbent-code" not in prompts[0]
    assert "SKELETON" in prompts[0]
    assert "incumbent-code" in prompts[1]
    assert generator.snapshot_state()["proposal_contexts"] == (
        create.to_payload(),
        refine.to_payload(),
    )

    resumed = LlmProposalGenerator(
        MockProvider(LlmResponse("proposal", "mock")),
        "mock",
        render=lambda candidate: (
            "SKELETON: define crossover"
            if candidate is None
            else f"REFINE SOURCE: {candidate}"
        ),
        parse=str,
        configuration_id="create-refine-v1",
    )
    resumed.restore_state(generator.snapshot_state())
    assert resumed.snapshot_state()["proposal_contexts"] == (
        create.to_payload(),
        refine.to_payload(),
    )


def test_optional_simplify_perturb_prompt_only_changes_create_and_refine_tasks():
    provider = MockProvider(LlmResponse("proposal", "mock"))
    generator = LlmProposalGenerator(
        provider,
        "mock",
        render=lambda candidate: f"SOURCE: {candidate}" if candidate else "CONTRACT",
        parse=str,
        variation_prompts="simplify_perturb",
    )
    create = ProposalStrategyContext(0, "create", None, None, "inc", "inc-sha")
    refine = ProposalStrategyContext(1, "refine", "inc", "inc-sha", "inc", "inc-sha")
    feedback = FeedbackArtifact("disabled", None, {})

    generator.generate_with_context("incumbent-code", 0, feedback, create)
    generator.generate_with_context("incumbent-code", 1, feedback, refine)

    assert "RANDOM STRUCTURAL PERTURBATION" in provider.request_records[0].prompt
    assert "SIMPLIFY INCUMBENT" in provider.request_records[1].prompt
    assert "incumbent-code" not in provider.request_records[0].prompt
    assert "incumbent-code" in provider.request_records[1].prompt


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
    assert captured.value.stage == "parsing"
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


@pytest.mark.parametrize(
    ("field", "value", "diagnostic"),
    (
        ("model", "different-model", "model does not match"),
        ("request_id", "other-request", "request identity does not match"),
        ("prompt_sha256", "0" * 64, "prompt hash does not match"),
        ("effective_sha256", "1" * 64, "request hash does not match"),
    ),
)
def test_generator_rejects_response_for_different_effective_request(
    field, value, diagnostic
):
    request = LlmRequest("parent", "requested-model", request_id="llamea-0")
    response = replace(
        LlmResponse(
            "proposal",
            request.model,
            request_id=request.request_id,
            prompt_sha256=request.prompt_sha256,
            effective_sha256=request.effective_sha256,
            parameters=request.parameters,
        ),
        **{field: value},
    )

    class MismatchedResponseProvider(RecordingProvider):
        def complete(self, effective_request):
            self.record_attempt(effective_request, response, "completed")
            return response

    provider = MismatchedResponseProvider()
    validation_calls = []
    parsing_calls = []
    generator = LlmProposalGenerator(
        provider,
        "requested-model",
        str,
        lambda text: parsing_calls.append(text),
        validate=lambda text: validation_calls.append(text),
    )

    with pytest.raises(InvalidProposalError) as captured:
        generator("parent", 0)

    error = captured.value
    assert error.stage == "provider"
    assert error.cause_type.startswith("ResponseIdentityMismatch:")
    assert diagnostic in error.cause_type
    assert error.request_id == "llamea-0"
    assert error.response_received
    assert error.retryable is False
    assert len(provider.attempt_records) == 1
    assert provider.attempt_records[0].request_id == "llamea-0"
    assert validation_calls == []
    assert parsing_calls == []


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


def test_provider_failure_is_checkpointed_and_replay_resumes_next_attempt(tmp_path):
    first_request = LlmRequest("parent:4", "mock", request_id="recover-0")
    next_request = LlmRequest("parent:4", "mock", request_id="recover-1")
    failed_response = LlmResponse(
        "",
        "mock",
        request_id=first_request.request_id,
        prompt_sha256=first_request.prompt_sha256,
        effective_sha256=first_request.effective_sha256,
        parameters=first_request.parameters,
        error=LlmError("TEMPORARY", "local provider unavailable", retryable=True),
    )
    successful_response = LlmResponse(
        "3",
        "mock",
        request_id=next_request.request_id,
        prompt_sha256=next_request.prompt_sha256,
        effective_sha256=next_request.effective_sha256,
        parameters=next_request.parameters,
    )
    responses = (failed_response, successful_response)
    config = LLaMEAConfig(iterations=1, generation_retries=1)
    captured = []

    def make_generator():
        return LlmProposalGenerator(
            ReplayProvider(responses),
            "mock",
            lambda candidate: f"parent:{candidate}",
            str,
            request_id_prefix="recover",
            configuration_id="provider-recovery-v1",
        )

    def evaluate(candidates):
        return tuple(float(item.candidate) for item in candidates)

    def interrupt_after_checkpoint(state):
        captured.append(state)
        if state.generation_failures:
            raise RuntimeError("simulated interruption after checkpoint")

    with pytest.raises(RuntimeError, match="simulated interruption"):
        run_llamea(
            "4",
            config,
            generate=make_generator(),
            evaluate_cohort=evaluate,
            candidate_fingerprint=str,
            checkpoint_observer=interrupt_after_checkpoint,
        )

    checkpoint = captured[-1]
    assert checkpoint.completed_iterations == 0
    assert checkpoint.incumbent == "4"
    assert checkpoint.incumbent_score == 4.0
    assert checkpoint.generation_state["ordinal"] == 1
    assert checkpoint.generation_failures[-1].request_id == "recover-0"
    assert checkpoint.generation_failures[-1].response_received
    assert checkpoint.generation_failures[-1].stage == "provider"

    path = tmp_path / "provider-failure.json"
    identity = CheckpointIdentity("provider-recovery", "llamea-v1")
    save_llamea_checkpoint(
        path, identity=identity, state=checkpoint, encode_candidate=str
    )
    _, restored = load_llamea_checkpoint(
        path, expected_identity=identity, decode_candidate=str
    )
    result = run_llamea(
        "4",
        config,
        generate=make_generator(),
        evaluate_cohort=evaluate,
        candidate_fingerprint=str,
        resume_state=restored,
    )

    assert result.proposals == ("3",)
    assert result.scores == (4.0, 3.0)
    assert result.accepted == (True,)
    assert result.generation_failures == checkpoint.generation_failures
    assert result.feedback[0].repair_stage is None


def test_response_backed_parsing_failure_informs_the_next_prompt(tmp_path):
    class SequenceProvider:
        def __init__(self):
            self.prompts = []
            self.index = 0

        def complete(self, request):
            self.prompts.append(request.prompt)
            responses = ("not-an-integer", "3")
            response = LlmResponse(responses[self.index], "mock")
            self.index += 1
            return response

        def snapshot_state(self):
            return {"index": self.index}

        def restore_state(self, state):
            self.index = state["index"]

    def make_generator(provider):
        return LlmProposalGenerator(
            provider,
            "mock",
            render=lambda candidate: f"improve:{candidate}",
            parse=int,
            configuration_id="repair-feedback-v1",
        )

    provider = SequenceProvider()
    generator = make_generator(provider)
    captured = []

    def interrupt_after_failure(state):
        if state.generation_failures:
            captured.append(state)
            raise RuntimeError("interrupt after invalid response")

    with pytest.raises(RuntimeError, match="interrupt after invalid response"):
        run_llamea(
            4,
            LLaMEAConfig(iterations=1, generation_retries=1),
            generate=generator,
            generate_with_feedback=generator.generate_with_feedback,
            evaluate_cohort=lambda cohort: tuple(
                float(item.candidate) for item in cohort
            ),
            candidate_fingerprint=str,
            checkpoint_observer=interrupt_after_failure,
        )

    resumed_provider = SequenceProvider()
    resumed_generator = make_generator(resumed_provider)
    result = run_llamea(
        4,
        LLaMEAConfig(iterations=1, generation_retries=1),
        generate=resumed_generator,
        generate_with_feedback=resumed_generator.generate_with_feedback,
        evaluate_cohort=lambda cohort: tuple(float(item.candidate) for item in cohort),
        candidate_fingerprint=str,
        resume_state=captured[0],
    )

    assert len(provider.prompts) == 1
    assert "previous proposal failed" not in provider.prompts[0]
    assert len(resumed_provider.prompts) == 1
    assert (
        "previous proposal failed parsing (ValueError)" in resumed_provider.prompts[0]
    )
    assert "Ranking feedback" not in resumed_provider.prompts[0]
    assert result.feedback[0].policy == "disabled"
    assert result.feedback[0].values == {}
    assert result.feedback[0].repair_stage == "parsing"
    assert result.feedback[0].repair_cause_type == "ValueError"
    path = tmp_path / "repair-feedback.json"
    identity = CheckpointIdentity("repair-feedback", "llamea-v1")
    save_llamea_checkpoint(
        path,
        identity=identity,
        state=result.checkpoint_state,
        encode_candidate=lambda candidate: candidate,
    )
    _, restored = load_llamea_checkpoint(
        path,
        expected_identity=identity,
        decode_candidate=int,
    )
    assert restored.feedback == result.feedback


def test_nonretryable_provider_failure_cannot_be_retried_after_resume():
    request = LlmRequest("parent:4", "mock", request_id="permanent-0")
    response = LlmResponse(
        "",
        "mock",
        request_id=request.request_id,
        prompt_sha256=request.prompt_sha256,
        effective_sha256=request.effective_sha256,
        parameters=request.parameters,
        error=LlmError("BAD_REQUEST", "request rejected", retryable=False),
    )
    provider = ReplayProvider((response,))
    generator = LlmProposalGenerator(
        provider,
        "mock",
        lambda candidate: f"parent:{candidate}",
        str,
        request_id_prefix="permanent",
        configuration_id="nonretryable-provider-v1",
    )

    def evaluate(candidates):
        return tuple(float(item.candidate) for item in candidates)

    captured = []
    with pytest.raises(InvalidProposalError):
        run_llamea(
            "4",
            LLaMEAConfig(iterations=1, generation_retries=3),
            generate=generator,
            evaluate_cohort=evaluate,
            candidate_fingerprint=str,
            checkpoint_observer=captured.append,
        )

    failed = captured[-1]
    assert failed.generation_failures[-1].retryable is False
    with pytest.raises(RuntimeError, match="not retryable"):
        run_llamea(
            "4",
            LLaMEAConfig(iterations=1, generation_retries=3),
            generate=generator,
            evaluate_cohort=evaluate,
            candidate_fingerprint=str,
            resume_state=failed,
        )
    assert len(provider.request_records) == 1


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

    class SnapshotEvaluator:
        ranking_snapshot = None

        def __call__(self, cohort):
            fronts = {
                item.candidate_id: [[float(index), float(len(cohort) - index)]]
                for index, item in enumerate(cohort)
            }
            self.ranking_snapshot = rank_cohort(fronts)
            return tuple(
                self.ranking_snapshot.fitness[item.candidate_id] for item in cohort
            )

    evaluator = SnapshotEvaluator()
    artifacts = []

    def feedback_factory(*_):
        snapshot = evaluator.ranking_snapshot
        assert snapshot is not None
        artifact = FeedbackArtifact(
            "ranking",
            snapshot.snapshot_id,
            dict(snapshot.fitness),
            incumbent_id="incumbent",
            proposal_id="proposal",
            accepted=False,
        )
        artifacts.append(artifact)
        return artifact

    run_llamea(
        "incumbent",
        LLaMEAConfig(iterations=2),
        generate=generator,
        generate_with_feedback=generator.generate_with_feedback,
        feedback_factory=feedback_factory,
        evaluate_cohort=evaluator,
        candidate_fingerprint=str,
    )

    disabled_prompt = "incumbent"
    assert provider.request_records[0].prompt == disabled_prompt
    assert "Ranking feedback" in provider.request_records[1].prompt
    assert "incumbent_mean_rank" in provider.request_records[1].prompt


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


def test_two_truncated_repairs_restart_construction():
    provider = MockProvider(LlmResponse("complete operator", "mock"))
    generator = LlmProposalGenerator(provider, "mock", str, str)
    feedback = FeedbackArtifact(
        "disabled",
        None,
        {},
        repair_stage="validation",
        repair_cause_type="InvalidOffspring",
        truncated=True,
        truncation_retries=2,
    )
    generator.generate_with_feedback("candidate", 0, feedback)
    assert "from scratch" in provider.request_records[0].prompt
