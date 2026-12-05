"""Production composition tests for configured, sandboxed LLaMEA runs."""

from __future__ import annotations

import json
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

from mohh.configuration_llamea import (
    LLaMEAExperimentConfig,
    LLaMEAInstanceConfig,
)
from mohh.configuration_models import ComponentConfig
from mohh.experiments.llamea import run_llamea_experiment
from mohh.infrastructure.llm_contracts import LlmRequest, LlmResponse
from mohh.infrastructure.llm_ollama import OllamaProvider
from mohh.infrastructure.llm_openai_compatible import OpenAICompatibleProvider
from mohh.infrastructure.permutation_source_artifact import (
    PermutationSourceArtifact,
)
from mohh.infrastructure.sandbox import BubblewrapSandbox, SandboxPolicy
from mohh.problems.registry import ProblemRegistry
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
        moea=ComponentConfig("nsga2", {"population_size": 6, "generations": 1}),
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
    assert (run_directory / f"operators/{result.incumbent.source_sha256}.py").is_file()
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


def test_ranking_feedback_is_included_only_after_a_comparable_iteration(tmp_path):
    provider = SourceProvider()
    _run(tmp_path, _config(iterations=2, feedback="ranking"), provider)

    assert len(provider.prompts) == 2
    assert "Ranking feedback" not in provider.prompts[0]
    assert "Ranking feedback (lower is better)" in provider.prompts[1]
    run_directory = _run_directory(tmp_path / "experiments")
    checkpoints = sorted((run_directory / "checkpoints").glob("*.json"))
    assert len(checkpoints) >= 3


def test_local_operator_prompt_specifies_valid_cycle_crossover_without_imports():
    from mohh.experiments.llamea_generation import render_permutation_prompt

    prompt = render_permutation_prompt(PermutationSourceArtifact.create(INITIAL_SOURCE))

    assert "Implement Cycle Crossover (CX)" in prompt
    assert "do not import modules" in prompt
    assert "each containing every parent value exactly once" in prompt
    assert "random_seed is required by the signature but unused" in prompt


def test_configured_ledger_is_stored_inside_the_run(tmp_path):
    provider = SourceProvider()
    _run(tmp_path, _config(ledger_path="local-events.jsonl"), provider)

    run_directory = _run_directory(tmp_path / "experiments")
    assert (run_directory / "llm" / "local-events.jsonl").is_file()
    assert not (run_directory / "llm" / "events.jsonl").exists()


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

    with pytest.raises(TypeError, match="Bubblewrap sandbox"):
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
        "error_type": "RuntimeError"
    }
    initial_hash = sha256(INITIAL_SOURCE.strip().encode()).hexdigest()
    assert (run_directory / f"operators/{initial_hash}.py").is_file()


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
