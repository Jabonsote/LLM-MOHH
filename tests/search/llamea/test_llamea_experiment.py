"""Production composition tests for configured, sandboxed LLaMEA runs."""

from __future__ import annotations

import json
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

from mohh.configuration.llamea import (
    LLaMEAExperimentConfig,
    LLaMEAInstanceConfig,
)
from mohh.configuration.models import ComponentConfig
from mohh.experiments.llamea import run_llamea_experiment
from mohh.infrastructure.llm_contracts import LlmRequest, LlmResponse
from mohh.infrastructure.llm_ollama import OllamaProvider
from mohh.infrastructure.llm_openai_compatible import OpenAICompatibleProvider
from mohh.infrastructure.permutation_source_artifact import (
    PermutationSourceArtifact,
)
from mohh.infrastructure.sandbox import (
    BubblewrapSandbox,
    SandboxPolicy,
    SandboxResult,
    SandboxUnavailable,
)
from mohh.infrastructure.sandboxed_permutation_protocol import RESULT_MARKER
from mohh.problems.registry import ProblemRegistry
from mohh.search.llamea.errors import LLaMEAEvaluationError
from mohh.search.llamea.generation_config import LlmGenerationConfig
from mohh.search.llamea.models import LLaMEAConfig

INITIAL_SOURCE = """\
def crossover(parent_a, parent_b, random_seed):
    return parent_a[:], parent_b[:]
"""
PROPOSAL_SOURCE = """\
def crossover(parent_a, parent_b, random_seed):
    return parent_b[:], parent_a[:]
"""


@pytest.fixture(autouse=True)
def deterministic_bubblewrap(monkeypatch):
    """Keep orchestration tests independent of host namespace permissions."""

    class DeterministicSession:
        def __init__(self, source):
            self.swap = "return parent_b[:], parent_a[:]" in source

        def execute(self, payload):
            inputs = json.loads(payload)["inputs"]
            children = [
                [second, first] if self.swap else [first, second]
                for first, second, _seed in inputs
            ]
            return SandboxResult(
                (RESULT_MARKER + json.dumps(children) + "\n").encode(), b"", 0
            )

        def close(self):
            return None

    monkeypatch.setattr(
        BubblewrapSandbox,
        "open_session",
        lambda _self, source, _policy, _function_name="crossover": DeterministicSession(
            source
        ),
    )
    monkeypatch.setattr(
        BubblewrapSandbox,
        "execute",
        lambda *_args: SandboxResult(b"sandbox-ready-v1\n", b"", 0),
    )


class TinyPermutationProblem:
    representation = "permutation"
    n_var = 4
    n_obj = 2

    @property
    def content_sha256(self) -> str:
        return "a" * 64

    def evaluate(self, solution: np.ndarray) -> np.ndarray:
        values = np.asarray(solution)
        return np.asarray(
            [
                sum((index + 1) * int(value) for index, value in enumerate(values)),
                sum(
                    (self.n_var - index) * int(value)
                    for index, value in enumerate(values)
                ),
            ],
            dtype=np.int64,
        )


class SourceProvider:
    def __init__(self) -> None:
        self.prompts: list[str] = []

    def complete(self, request: LlmRequest) -> LlmResponse:
        self.prompts.append(request.prompt)
        return LlmResponse(
            text=PROPOSAL_SOURCE,
            model=request.model,
            request_id=request.request_id,
            prompt_sha256=request.prompt_sha256,
            effective_sha256=request.effective_sha256,
            parameters=request.parameters,
            response_id=f"mock-{len(self.prompts)}",
            input_tokens=13,
            output_tokens=5,
        )


class InvalidOnceSourceProvider(SourceProvider):
    def complete(self, request: LlmRequest) -> LlmResponse:
        self.prompts.append(request.prompt)
        text = (
            "def crossover(:\n    pass\n" if len(self.prompts) == 1 else PROPOSAL_SOURCE
        )
        return LlmResponse(
            text=text,
            model=request.model,
            request_id=request.request_id,
            prompt_sha256=request.prompt_sha256,
            effective_sha256=request.effective_sha256,
            parameters=request.parameters,
            response_id=f"mock-{len(self.prompts)}",
        )


def _config(
    *,
    iterations: int = 1,
    feedback: str = "disabled",
    split: str = "synthetic",
    ledger_path: str | None = None,
) -> LLaMEAExperimentConfig:
    return LLaMEAExperimentConfig(
        search=LLaMEAConfig(iterations=iterations, generation_retries=0),
        generation=LlmGenerationConfig(
            provider="mock",
            model="local-test",
            max_requests=iterations,
            ledger_path=ledger_path,
        ),
        instances=(LLaMEAInstanceConfig("tiny-instance", ComponentConfig("tiny")),),
        moea=ComponentConfig("nsga2", {"population_size": 6, "generations": 2}),
        context_id="llamea-test",
        initial_source_path="initial.py",
        dataset_split=split,
        seed=31,
        feedback_policy=feedback,
        sandbox=SandboxPolicy(max_seconds=2.0, max_output_bytes=16_384),
    )


def _run(
    tmp_path: Path,
    config: LLaMEAExperimentConfig,
    provider: SourceProvider,
):
    config_dir = tmp_path / "config"
    config_dir.mkdir(exist_ok=True)
    (config_dir / "initial.py").write_text(INITIAL_SOURCE, encoding="utf-8")
    for path in config.strong_priors:
        prior = config_dir / path
        prior.parent.mkdir(parents=True, exist_ok=True)
        prior.write_text(PROPOSAL_SOURCE, encoding="utf-8")
    registry = ProblemRegistry({"tiny": lambda: TinyPermutationProblem()})
    return run_llamea_experiment(
        config,
        configuration_directory=config_dir,
        output_root=tmp_path / "experiments",
        problem_registry=registry,
        provider_factories={"mock": lambda _settings: provider},
        sandbox=BubblewrapSandbox(),
    )


def _run_directory(root: Path) -> Path:
    return next(root.glob("*/runs/*"))


def test_configured_experiment_runs_and_persists_hash_named_source_and_json_checkpoints(
    tmp_path,
):
    provider = SourceProvider()
    result = _run(tmp_path, _config(), provider)

    assert result.iterations == 1
    assert result.proposals[0].source == PROPOSAL_SOURCE.strip()
    assert provider.prompts and "Ranking feedback" not in provider.prompts[0]

    run_directory = _run_directory(tmp_path / "experiments")
    usage = json.loads((run_directory / "results/strategy-usage.json").read_text())
    assert sum(group["requests"] for group in usage.values()) == 1
    assert sum(group.get("input_tokens", 0) for group in usage.values()) == 13
    assert sum(group.get("output_tokens", 0) for group in usage.values()) == 5
    assert all(group["estimated_prompt_tokens"] > 0 for group in usage.values())
    retry_tokens = json.loads(
        (run_directory / "results/retry-and-token-summary.json").read_text()
    )
    costs = json.loads((run_directory / "costs.json").read_text())
    assert costs["objective_evaluations"] > 0
    assert retry_tokens["llm"]["requests"] == 1
    assert retry_tokens["llm"]["provider_attempts"] == 1
    assert retry_tokens["llm"]["input_tokens_reported"] == 13
    assert retry_tokens["llm"]["output_tokens_reported"] == 5
    assert retry_tokens["llm"]["input_tokens_estimated"] > 0
    assert retry_tokens["llm"]["estimated_prompt_requests"] == 1
    assert retry_tokens["generation_failures"]["total"] == 0
    statuses = sorted(run_directory.glob("status-*.json"))
    assert json.loads(statuses[-1].read_text())["status"] == "completed"
    resolved = json.loads((run_directory / "raw/resolved-run.json").read_text())
    assert resolved["dataset_split"] == "synthetic"
    assert resolved["provenance"]["llm_ledger_policy"] == "run-local"
    configuration = json.loads(
        (run_directory.parent.parent / "configuration.json").read_text()
    )
    provenance = json.loads(
        (run_directory.parent.parent / "provenance.json").read_text()
    )
    expected_initial_hash = sha256(INITIAL_SOURCE.strip().encode()).hexdigest()
    assert configuration["initial_source_sha256"] == expected_initial_hash
    assert provenance["initial_source_sha256"] == expected_initial_hash
    assert provenance["instances"][0]["content_sha256"] == "a" * 64
    assert provenance["instances"][0]["identity_sha256"]
    generation_dir = run_directory / f"operators/generation-{result.iterations:04d}"
    assert (generation_dir / f"{result.incumbent.source_sha256}.py").is_file()
    assert (run_directory / "results/llamea-result.json").is_file()
    checkpoints = sorted((run_directory / "checkpoints").glob("*.json"))
    assert len(checkpoints) >= 2
    assert len({item.name for item in checkpoints}) == len(checkpoints)
    for checkpoint in checkpoints:
        assert json.loads(checkpoint.read_text())["schema"] == "llamea-checkpoint-1"
    assert list((run_directory / "artifact-index").glob("*.json"))
    ledger = (run_directory / "llm" / "events.jsonl").read_text().splitlines()
    assert [json.loads(line)["event_type"] for line in ledger] == [
        "llm.request",
        "llm.attempt",
        "llm.response",
    ]


def test_sandbox_preflight_fails_before_prior_screening_or_llm_call(
    tmp_path, monkeypatch
):
    from mohh.experiments.llamea import run_llamea_experiment

    provider = SourceProvider()
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    (config_dir / "initial.py").write_text(INITIAL_SOURCE, encoding="utf-8")
    config = replace(_config(), strong_priors=("priors/alternate.py",))
    prior = config_dir / "priors/alternate.py"
    prior.parent.mkdir()
    prior.write_text(PROPOSAL_SOURCE, encoding="utf-8")

    def unavailable(*_args):
        raise SandboxUnavailable("bubblewrap cannot initialize isolation")

    monkeypatch.setattr(BubblewrapSandbox, "open_session", unavailable)
    with pytest.raises(SandboxUnavailable, match="cannot initialize"):
        run_llamea_experiment(
            config,
            configuration_directory=config_dir,
            output_root=tmp_path / "experiments",
            problem_registry=ProblemRegistry(
                {"tiny": lambda: TinyPermutationProblem()}
            ),
            provider_factories={"mock": lambda _settings: provider},
            sandbox=BubblewrapSandbox(),
        )

    run_directory = _run_directory(tmp_path / "experiments")
    status = json.loads(sorted(run_directory.glob("status-*.json"))[-1].read_text())
    assert status["status"] == "failed"
    assert status["details"]["experiment_stage"] == "sandbox-preflight"
    assert provider.prompts == []


def test_transient_behavior_probe_infrastructure_failure_is_retried(
    tmp_path, monkeypatch
):
    import mohh.experiments.llamea_experiment_search as search

    provider = SourceProvider()
    config = replace(
        _config(),
        search=LLaMEAConfig(iterations=1, evaluation_retries=1),
    )
    attempts = {}

    def behavior_profile(candidate, *_args):
        attempts[candidate.source] = attempts.get(candidate.source, 0) + 1
        if (
            candidate.source == PROPOSAL_SOURCE.strip()
            and attempts[candidate.source] == 1
        ):
            raise SandboxUnavailable("transient isolation startup failure")
        return "b" * 64, ""

    monkeypatch.setattr(search, "behavior_profile", behavior_profile)
    result = _run(tmp_path, config, provider)

    assert result.iterations == 1
    assert attempts[PROPOSAL_SOURCE.strip()] == 2


@pytest.mark.parametrize(
    "cause", ["InvalidOffspring", "ProbeTimeout"]
)
def test_invalid_probe_repairs_before_evaluation(tmp_path, monkeypatch, cause):
    import mohh.experiments.llamea_experiment_search as search
    from mohh.search.llamea.errors import ProbeFailure

    provider = SourceProvider()
    config = replace(
        _config(),
        generation=replace(_config().generation, max_requests=2),
        search=LLaMEAConfig(iterations=1, generation_retries=1),
    )

    def probe(candidate, *_args):
        if candidate.source == PROPOSAL_SOURCE.strip() and len(provider.prompts) == 1:
            raise ProbeFailure(
                cause,
                "sandbox crossover must return two valid permutations. Child 1, n=50"
                if cause == "InvalidOffspring"
                else "sandbox execution failed",
            )
        return "b" * 64, ""

    monkeypatch.setattr(search, "behavior_profile", probe)
    result = _run(tmp_path, config, provider)
    assert result.iterations == 1
    assert [failure.stage for failure in result.generation_failures] == ["validation"]
    assert len(provider.prompts) == 2
    assert result.generation_failures[0].cause_type == cause
    if cause == "InvalidOffspring":
        assert "Child 1, n=50" in provider.prompts[1]


def test_behavior_probe_failure_does_not_turn_into_parsing_failure(
    tmp_path, monkeypatch
):
    import mohh.experiments.llamea_experiment_search as search
    from mohh.search.llamea.errors import ProbeFailure

    provider = SourceProvider()
    config = replace(_config(), search=LLaMEAConfig(iterations=1))

    def behavior_profile_failure(*_args):
        raise ProbeFailure("ProbeExecutionError", "sandbox execution failed")

    monkeypatch.setattr(search, "behavior_profile", behavior_profile_failure)
    result = _run(tmp_path, config, provider)

    assert result.iterations == 1
    assert result.generation_failures == ()
    assert len(provider.prompts) == 1
    run_directory = _run_directory(tmp_path / "experiments")
    checkpoint = json.loads(
        sorted((run_directory / "checkpoints").glob("*.json"))[-1].read_text()
    )
    notes = checkpoint["state"]["generation_state"]["proposal_notes"]
    assert "ProbeExecutionError" in notes[0]["behavior"]
    assert "evaluate the proposal directly" in notes[0]["behavior"]


def test_checkpoint_metadata_sidecar_is_not_a_search_checkpoint(tmp_path):
    from types import SimpleNamespace

    from mohh.experiments.llamea_resume import _has_search_checkpoint

    checkpoints = tmp_path / "checkpoints"
    checkpoints.mkdir()
    run = SimpleNamespace(directory=tmp_path)
    (checkpoints / "checkpoint-000000.meta").write_text("{}")

    assert not _has_search_checkpoint(run)

    (checkpoints / "checkpoint-000000.json").write_text("{}")
    assert _has_search_checkpoint(run)


def test_terminal_failure_marks_existing_progress_views(tmp_path):
    from mohh.experiments.llamea_run_status import _mark_progress_terminal
    from mohh.experiments.store import ExperimentRun

    run_directory = tmp_path / "run"
    run_directory.mkdir()
    (run_directory / "progress.status.txt").write_text(
        "phase=running generation=3\n", encoding="utf-8"
    )
    (run_directory / "progress.view.txt").write_text(
        "phase        : RUNNING\n", encoding="utf-8"
    )
    run = ExperimentRun("experiment", "run", run_directory)

    _mark_progress_terminal(run, "failed", ValueError("boom"), "search")

    assert "phase=failed" in (run_directory / "progress.status.txt").read_text()
    assert (
        "terminal_error=ValueError"
        in (run_directory / "progress.status.txt").read_text()
    )
    assert "phase        : FAILED" in (run_directory / "progress.view.txt").read_text()


def test_configured_experiment_screens_priors_together_before_search(tmp_path):
    provider = SourceProvider()
    result = _run(
        tmp_path,
        replace(_config(), strong_priors=("priors/alternate.py",)),
        provider,
    )


    run_directory = _run_directory(tmp_path / "experiments")
    screening = json.loads(
        (run_directory / "events/strong-prior-screening.json").read_text()
    )
    checkpoint = result.checkpoint_state

    assert screening["schema"] == "llamea-prior-screening-1"
    assert checkpoint is not None
    assert screening["snapshot_id"]
    assert screening["objective_evaluations"] > 0
    assert [item["candidate_id"] for item in screening["evaluations"]] == [
        "llamea:prior:initial",
        "llamea:prior:0001",
    ]
    assert sum(item["selected"] for item in screening["evaluations"]) == 1
    selected = next(item for item in screening["evaluations"] if item["selected"])
    assert selected["fingerprint"] == (checkpoint.initial_candidate.artifact_sha256)
    assert checkpoint.initial_candidate.source in provider.prompts[0]
    assert (
        run_directory / f"operators/generation-0000/{selected['fingerprint']}.json"
    ).is_file()
    prior_ids = {item["candidate_id"] for item in screening["evaluations"]}
    evaluator_state = checkpoint.evaluator_state
    assert evaluator_state is not None
    historical_ids = evaluator_state["candidate_fingerprints"]
    assert prior_ids <= set(historical_ids)


def test_llamea_checkpoint_writer_continues_existing_sequence(tmp_path):
    from mohh.experiments.llamea_experiment_search import LLaMEACheckpointWriter
    from mohh.experiments.store import ExperimentRun

    run_directory = tmp_path / "run"
    (run_directory / "checkpoints").mkdir(parents=True)
    (run_directory / "checkpoints/checkpoint-000482.json").write_text("{}")
    run = ExperimentRun("experiment", "run", run_directory)

    writer = LLaMEACheckpointWriter(
        run,
        target_iterations=10,
        generator=object(),
        ledger_path=run_directory / "llm/events.jsonl",
    )

    assert writer._sequence == 483


def test_failed_prior_screening_restarts_full_cohort_and_preserves_source(
    tmp_path, monkeypatch
):
    config = replace(_config(), strong_priors=("priors/alternate.py",))
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    (config_dir / "initial.py").write_text(INITIAL_SOURCE, encoding="utf-8")
    prior = config_dir / "priors" / "alternate.py"
    prior.parent.mkdir()
    prior.write_text(PROPOSAL_SOURCE, encoding="utf-8")
    output_root = tmp_path / "experiments"
    registry = ProblemRegistry({"tiny": lambda: TinyPermutationProblem()})

    def fail_screening(*_args, **_kwargs):
        def fail(_cohort):
            raise KeyboardInterrupt

        return fail

    with monkeypatch.context() as patch:
        patch.setattr(
            "mohh.experiments.llamea_experiment_search.build_permutation_evaluator",
            fail_screening,
        )
        with pytest.raises(KeyboardInterrupt):
            run_llamea_experiment(
                config,
                configuration_directory=config_dir,
                output_root=output_root,
                problem_registry=registry,
                provider_factories={"mock": lambda _settings: SourceProvider()},
                sandbox=BubblewrapSandbox(),
            )

    source_run = _run_directory(output_root)
    source_statuses = sorted(source_run.glob("status-*.json"))
    source_status = json.loads(source_statuses[-1].read_text())
    source_files = {
        path.relative_to(source_run): path.read_bytes()
        for path in source_run.rglob("*")
        if path.is_file()
    }
    assert source_status["status"] == "interrupted"
    assert source_status["details"]["experiment_stage"] == "prior-screening"
    assert not (source_run / "events/strong-prior-screening.json").exists()

    operator_file = next(source_run.glob("operators/generation-0000/*.py"))
    operator_source = operator_file.read_bytes()
    try:
        operator_file.write_bytes(b"changed")
        with pytest.raises(ValueError, match="integrity check failed"):
            run_llamea_experiment(
                config,
                configuration_directory=config_dir,
                output_root=output_root,
                problem_registry=registry,
                provider_factories={"mock": lambda _settings: SourceProvider()},
                sandbox=BubblewrapSandbox(),
                resume_from=source_run,
            )
    finally:
        operator_file.write_bytes(operator_source)

    with pytest.raises(ValueError, match="configuration does not match"):
        run_llamea_experiment(
            replace(config, seed=config.seed + 1),
            configuration_directory=config_dir,
            output_root=output_root,
            problem_registry=registry,
            provider_factories={"mock": lambda _settings: SourceProvider()},
            sandbox=BubblewrapSandbox(),
            resume_from=source_run,
        )
    assert len(tuple(source_run.parent.glob("seed-*"))) == 1

    result = run_llamea_experiment(
        config,
        configuration_directory=config_dir,
        output_root=output_root,
        problem_registry=registry,
        provider_factories={"mock": lambda _settings: SourceProvider()},
        sandbox=BubblewrapSandbox(),
        resume_from=source_run,
    )

    runs = sorted(source_run.parent.glob("seed-*"))
    resumed_run = next(item for item in runs if item != source_run)
    lineage = json.loads((resumed_run / "events/resume-lineage.json").read_text())
    screening = json.loads(
        (resumed_run / "events/strong-prior-screening.json").read_text()
    )
    assert result.iterations == 1
    assert lineage["source_run_id"] == source_run.name
    assert lineage["policy"] == "restart-full-cohort"
    assert [item["candidate_id"] for item in screening["evaluations"]] == [
        "llamea:prior:initial",
        "llamea:prior:0001",
    ]
    assert source_files == {
        path.relative_to(source_run): path.read_bytes()
        for path in source_run.rglob("*")
        if path.is_file()
    }


def test_resume_rejects_a_completed_prior_screening(tmp_path):
    config = replace(_config(), strong_priors=("priors/alternate.py",))
    provider = SourceProvider()
    _run(tmp_path, config, provider)
    source_run = _run_directory(tmp_path / "experiments")
    config_dir = tmp_path / "config"

    with pytest.raises(ValueError, match="completed LLaMEA prior screenings"):
        run_llamea_experiment(
            config,
            configuration_directory=config_dir,
            output_root=tmp_path / "experiments",
            problem_registry=ProblemRegistry(
                {"tiny": lambda: TinyPermutationProblem()}
            ),
            provider_factories={"mock": lambda _settings: SourceProvider()},
            sandbox=BubblewrapSandbox(),
            resume_from=source_run,
        )

    assert len(tuple(source_run.parent.glob("seed-*"))) == 1


def test_ranking_feedback_is_included_only_after_a_comparable_iteration(tmp_path):
    provider = SourceProvider()
    result = _run(tmp_path, _config(iterations=2, feedback="ranking"), provider)

    assert len(provider.prompts) == 2
    assert "Ranking feedback" not in provider.prompts[0]
    assert "Ranking feedback (lower is better)" in provider.prompts[1]
    context_id = result.feedback[1].context_id
    assert context_id is not None
    assert "scope=previous_evaluated_cohort_only" in provider.prompts[1]
    assert "incumbent_mean_rank=" in provider.prompts[1]
    assert "proposal_mean_rank=" in provider.prompts[1]
    assert "context_id" not in provider.prompts[1]
    run_directory = _run_directory(tmp_path / "experiments")
    persisted = json.loads((run_directory / "results/llamea-result.json").read_text())
    assert persisted["feedback"][0] == {
        "policy": "disabled",
        "context_id": None,
        "values": {},
        "reason": "no_comparable_cohort",
        "repair_stage": None,
        "repair_cause_type": None,
    }
    assert persisted["feedback"][1]["policy"] == "ranking"
    assert persisted["feedback"][1]["context_id"] == result.feedback[1].context_id
    assert persisted["feedback"][1]["values"] == dict(result.feedback[1].values)
    best_iteration = max(
        (index for index, accepted in enumerate(result.accepted, 1) if accepted),
        default=0,
    )
    assert persisted["best_iteration"] == best_iteration
    assert persisted["best_score"] == result.scores[best_iteration]
    assert (
        persisted["best_score_scope"]
        == "incumbent_proposal_cohort_at_last_acceptance"
    )
    checkpoints = sorted((run_directory / "checkpoints").glob("*.json"))
    assert len(checkpoints) >= 3


def test_create_refine_prompts_and_lineage_are_persisted(tmp_path):
    provider = SourceProvider()
    result = _run(tmp_path, _config(iterations=2), provider)

    persisted = json.loads(
        (
            _run_directory(tmp_path / "experiments") / "results/llamea-result.json"
        ).read_text()
    )
    trace = persisted["proposal_generation"]

    assert persisted["proposal_strategy_seed"] == 31
    assert len(trace) == len(provider.prompts) == 2
    for iteration, (entry, prompt) in enumerate(
        zip(trace, provider.prompts, strict=True)
    ):
        assert entry["iteration"] == iteration
        assert entry["compared_incumbent_id"]
        assert entry["compared_incumbent_fingerprint"]
        if entry["strategy"] == "create":
            assert entry["prompt_source_candidate_id"] is None
            assert entry["prompt_source_fingerprint"] is None
            assert "Current operator source:" not in prompt
            assert INITIAL_SOURCE.strip() not in prompt
        else:
            assert entry["prompt_source_candidate_id"] == entry["compared_incumbent_id"]
            assert (
                entry["prompt_source_fingerprint"]
                == entry["compared_incumbent_fingerprint"]
            )
            assert "INCUMBENT OPERATOR SOURCE:" in prompt
            assert INITIAL_SOURCE.strip() in prompt or PROPOSAL_SOURCE.strip() in prompt

    state = result.checkpoint_state
    assert state is not None
    assert state.proposal_strategy_seed == 31
    assert len(state.generation_state["proposal_contexts"]) == 2


def test_result_persists_retry_feedback_without_ranking_leakage(tmp_path):
    base = _config()
    config = replace(
        base,
        search=LLaMEAConfig(iterations=1, generation_retries=1),
        generation=replace(base.generation, max_requests=2),
    )
    provider = InvalidOnceSourceProvider()

    result = _run(tmp_path, config, provider)

    assert result.feedback[0].policy == "disabled"
    assert result.feedback[0].repair_stage == "parsing"
    assert len(provider.prompts) == 2
    assert all("Ranking feedback" not in prompt for prompt in provider.prompts)
    persisted = json.loads(
        (
            _run_directory(tmp_path / "experiments") / "results/llamea-result.json"
        ).read_text()
    )
    assert persisted["feedback"][0] == {
        "policy": "disabled",
        "context_id": None,
        "values": {},
        "reason": "no_comparable_cohort",
        "repair_stage": "parsing",
        "repair_cause_type": "ValueError",
    }


def test_local_operator_prompt_specifies_valid_cycle_crossover_without_imports():
    from mohh.experiments.llamea_generation import render_permutation_prompt

    prompt = render_permutation_prompt(
        PermutationSourceArtifact.create(INITIAL_SOURCE), template="compact"
    )

    assert "Implement Cycle Crossover (CX)" in prompt
    assert "do not import modules" in prompt
    assert "each containing every parent value exactly once" in prompt
    assert "random_seed is required by the signature but unused" in prompt


def test_mechanism_history_and_synthetic_matches_are_diagnostic(tmp_path):
    class Described(SourceProvider):
        def complete(self, request):
            response = super().complete(request)
            return replace(
                response,
                text="# Mechanism: Alternate cycles by length.\n```python\n"
                + PROPOSAL_SOURCE
                + "```",
            )

    provider = Described()
    base = _config()
    config = replace(
        base,
        search=replace(base.search, iterations=2, prompt_history=2, diversity=True),
        feedback_policy="ranking",
        generation=replace(base.generation, max_requests=2),
    )
    result = _run(tmp_path, config, provider)
    directory = _run_directory(tmp_path / "experiments") / "results"
    report = json.loads((directory / "behavior-fingerprints.json").read_text())
    assert report["schema"] == "llamea-behavior-v2"
    assert result.iterations == 2
    assert report["proposals"][1]["matches_iteration"] == 1
    assert report["proposals"][0]["behavior"] == (
        "Synthetic probes produced only parent copies."
    )
    assert "matches proposal 1" in report["proposals"][1]["behavior"]
    assert "mechanism=Alternate cycles by length." not in provider.prompts[1]
    assert (
        "behavior=Synthetic probes produced only parent copies." in provider.prompts[1]
    )
    assert "Synthetic probes produced only parent copies." in provider.prompts[1]
    assert result.proposals[0].source == PROPOSAL_SOURCE.strip()
    data = json.loads((directory / "llamea-result.json").read_text())
    assert data["proposal_notes"][0]["mechanism"] == "Alternate cycles by length."


def test_default_operator_prompt_uses_the_cluster_template():
    from mohh.experiments.llamea_generation import render_permutation_prompt

    prompt = render_permutation_prompt(PermutationSourceArtifact.create(INITIAL_SOURCE))

    assert "multi-objective Quadratic Assignment Problem" in prompt
    assert "# Mechanism:" in prompt and "# Modification:" in prompt
    assert "def crossover(parent_a, parent_b, random_seed)" in prompt


def test_configured_ledger_is_stored_inside_the_run(tmp_path):
    provider = SourceProvider()
    _run(tmp_path, _config(ledger_path="local-events.jsonl"), provider)

    run_directory = _run_directory(tmp_path / "experiments")
    assert (run_directory / "llm" / "local-events.jsonl").is_file()
    assert not (run_directory / "llm" / "events.jsonl").exists()
    assert (run_directory / "results/strategy-usage.json").is_file()


def test_nested_json_component_parameters_have_stable_instance_identity():
    from mohh.experiments.llamea_context import instance_identities

    config = _config()
    nested = ComponentConfig(
        "tiny",
        {"metadata": {"source": "fixture"}, "weights": [1, 2]},
    )
    configured = replace(
        config,
        instances=(LLaMEAInstanceConfig("tiny-instance", nested),),
    )

    identities = instance_identities(
        configured, {"tiny-instance": TinyPermutationProblem()}
    )

    assert identities[0]["problem_component"]["parameters"] == {
        "metadata": {"source": "fixture"},
        "weights": [1, 2],
    }


def test_generation_rejects_test_split_before_creating_experiment(tmp_path):
    with pytest.raises(ValueError, match="train or synthetic"):
        _config(split="test")
    assert not (tmp_path / "experiments").exists()


def test_generated_source_cannot_use_an_unapproved_executor(tmp_path):
    class InProcessExecutor:
        def execute(self, source, policy):
            raise AssertionError("untrusted source must never use this executor")

    config_dir = tmp_path / "config"
    config_dir.mkdir()
    (config_dir / "initial.py").write_text(INITIAL_SOURCE, encoding="utf-8")
    config = _config()

    with pytest.raises(TypeError, match="approved isolation sandbox"):
        run_llamea_experiment(
            config,
            configuration_directory=config_dir,
            output_root=tmp_path / "experiments",
            problem_registry=ProblemRegistry(
                {"tiny": lambda: TinyPermutationProblem()}
            ),
            provider_factories={"mock": lambda _settings: SourceProvider()},
            sandbox=InProcessExecutor(),  # type: ignore[arg-type]
        )


def test_source_content_changes_hash_named_experiment_identity(tmp_path):
    first_provider = SourceProvider()
    _run(tmp_path, _config(), first_provider)
    config_dir = tmp_path / "config"
    (config_dir / "initial.py").write_text(PROPOSAL_SOURCE, encoding="utf-8")
    second_provider = SourceProvider()
    run_llamea_experiment(
        _config(),
        configuration_directory=config_dir,
        output_root=tmp_path / "experiments",
        problem_registry=ProblemRegistry({"tiny": lambda: TinyPermutationProblem()}),
        provider_factories={"mock": lambda _settings: second_provider},
        sandbox=BubblewrapSandbox(),
    )

    experiments = tuple((tmp_path / "experiments").iterdir())
    assert len(experiments) == 2
    hashes = {
        json.loads((item / "configuration.json").read_text())["initial_source_sha256"]
        for item in experiments
    }
    assert len(hashes) == 2


def test_provider_factory_failure_persists_failed_run_status(tmp_path):
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    (config_dir / "initial.py").write_text(INITIAL_SOURCE, encoding="utf-8")

    def fail_factory(_settings):
        raise RuntimeError("mock provider setup failed")

    with pytest.raises(RuntimeError, match="mock provider setup failed"):
        run_llamea_experiment(
            _config(),
            configuration_directory=config_dir,
            output_root=tmp_path / "experiments",
            problem_registry=ProblemRegistry(
                {"tiny": lambda: TinyPermutationProblem()}
            ),
            provider_factories={"mock": fail_factory},
            sandbox=BubblewrapSandbox(),
        )

    run_directory = _run_directory(tmp_path / "experiments")
    statuses = sorted(run_directory.glob("status-*.json"))
    assert json.loads(statuses[-1].read_text())["status"] == "failed"
    assert json.loads(statuses[-1].read_text())["details"] == {
        "error_type": "RuntimeError",
        "experiment_stage": "search",
    }
    initial_hash = sha256(INITIAL_SOURCE.strip().encode()).hexdigest()
    assert (run_directory / f"operators/generation-0000/{initial_hash}.py").is_file()


def test_moea_evaluation_failure_persists_stage_without_candidate_score(
    tmp_path, monkeypatch
):
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    (config_dir / "initial.py").write_text(INITIAL_SOURCE, encoding="utf-8")

    def fail_evaluator(_cohort):
        raise OSError("MOEA worker stopped")

    monkeypatch.setattr(
        "mohh.experiments.llamea_experiment_search.build_permutation_evaluator",
        lambda *_args, **_kwargs: fail_evaluator,
    )
    with pytest.raises(LLaMEAEvaluationError):
        run_llamea_experiment(
            replace(_config(), search=LLaMEAConfig(iterations=1, evaluation_retries=0)),
            configuration_directory=config_dir,
            output_root=tmp_path / "experiments",
            problem_registry=ProblemRegistry(
                {"tiny": lambda: TinyPermutationProblem()}
            ),
            provider_factories={"mock": lambda _settings: SourceProvider()},
            sandbox=BubblewrapSandbox(),
        )

    run_directory = _run_directory(tmp_path / "experiments")
    statuses = sorted(run_directory.glob("status-*.json"))
    assert json.loads(statuses[-1].read_text())["details"] == {
        "candidate_ids": ["llamea:initial"],
        "error_type": "OSError",
        "failure_stage": "evaluation",
        "experiment_stage": "search",
    }
    assert not (run_directory / "results/llamea-result.json").exists()


def test_default_provider_factories_build_local_adapters_without_network_calls():
    from mohh.experiments.llamea import _provider_factories

    ollama = _provider_factories(LlmGenerationConfig("ollama", "small-local"), None)[
        "ollama"
    ](LlmGenerationConfig("ollama", "small-local"))
    compatible_config = LlmGenerationConfig(
        "openai-compatible", "local-model", endpoint="http://127.0.0.1:8000/v1"
    )
    compatible = _provider_factories(compatible_config, None)["openai-compatible"](
        compatible_config
    )

    assert isinstance(ollama, OllamaProvider)
    assert isinstance(compatible, OpenAICompatibleProvider)


def test_interrupted_search_resumes_latest_checkpoint_and_preserves_attempts(
    tmp_path, monkeypatch
):
    from mohh.infrastructure import SandboxResult
    from mohh.search.llamea.evaluation import PermutationCohortEvaluator

    class Session:
        def __init__(self, source):
            self.source = source

        def execute(self, payload):
            inputs = json.loads(payload)["inputs"]
            swap = "return parent_b[:], parent_a[:]" in self.source
            outputs = [
                [second, first] if swap else [first, second]
                for first, second, _seed in inputs
            ]
            return SandboxResult(
                ("__MOHH_OPERATOR_RESULT__" + json.dumps(outputs) + "\n").encode(),
                b"",
                0,
            )

        def close(self):
            pass

    class SessionSandbox(BubblewrapSandbox):
        def open_session(self, source, _policy, _function_name="crossover"):
            return Session(source)

        def execute(self, *_args):
            raise AssertionError("operator evaluation must use the session route")

    config = replace(
        _config(), generation=replace(_config().generation, max_requests=4)
    )
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    (config_dir / "initial.py").write_text(INITIAL_SOURCE, encoding="utf-8")
    output = tmp_path / "experiments"
    registry = ProblemRegistry({"tiny": lambda: TinyPermutationProblem()})
    original = PermutationCohortEvaluator.__call__
    interrupted = False

    def stop_during_comparison(self, cohort):
        nonlocal interrupted
        if len(cohort) == 2 and not interrupted:
            interrupted = True
            raise KeyboardInterrupt
        return original(self, cohort)

    monkeypatch.setattr(PermutationCohortEvaluator, "__call__", stop_during_comparison)
    with pytest.raises(KeyboardInterrupt):
        run_llamea_experiment(
            config,
            configuration_directory=config_dir,
            output_root=output,
            problem_registry=registry,
            provider_factories={"mock": lambda _settings: SourceProvider()},
            sandbox=SessionSandbox(),
        )
    source_run = _run_directory(output)
    monkeypatch.setattr(PermutationCohortEvaluator, "__call__", original)

    result = run_llamea_experiment(
        config,
        configuration_directory=config_dir,
        output_root=output,
        problem_registry=registry,
        provider_factories={"mock": lambda _settings: SourceProvider()},
        sandbox=SessionSandbox(),
        resume_from=source_run,
    )

    resumed_run = next(path for path in output.glob("*/runs/*") if path != source_run)
    request_ids = [
        event["payload"]["request_id"]
        for line in (resumed_run / "llm/events.jsonl").read_text().splitlines()
        if (event := json.loads(line))["event_type"] == "llm.request"
    ]
    lineage = json.loads((resumed_run / "events/resume-lineage.json").read_text())
    ledger_attempts = [
        event["payload"]
        for line in (resumed_run / "llm/events.jsonl").read_text().splitlines()
        if (event := json.loads(line))["event_type"] == "llm.attempt"
    ]
    costs = json.loads((resumed_run / "costs.json").read_text())
    assert result.iterations == 1
    assert len(result.proposals) == 1
    assert len(request_ids) == len(set(request_ids))
    assert lineage["resume_kind"] == "search"
    assert lineage["policy"] == "restore-last-complete-checkpoint"
    assert costs["llm_calls"] == len(ledger_attempts)
    assert costs["llm_input_tokens"] == sum(
        int(item.get("input_tokens") or 0) for item in ledger_attempts
    )
    assert costs["llm_output_tokens"] == sum(
        int(item.get("output_tokens") or 0) for item in ledger_attempts
    )
