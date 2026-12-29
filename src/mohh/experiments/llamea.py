"""Configured, persisted LLaMEA experiment use case."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from shutil import copyfile
from typing import Any

from mohh.configuration.llamea import LLaMEAExperimentConfig
from mohh.experiments.llamea_experiment_search import (
    build_search_evaluator,
    run_search,
    screen_prior_sources,
)
from mohh.experiments.llamea_experiment_setup import (
    ledger_path,
    prepare_llamea_run,
)
from mohh.experiments.llamea_generation import ProviderFactories
from mohh.experiments.llamea_generation import (
    build_feedback_factory as _feedback_factory,
)
from mohh.experiments.llamea_generation import (
    build_provider_factories as _provider_factories,
)
from mohh.experiments.llamea_generation import (
    render_permutation_prompt as _render_prompt,
)
from mohh.experiments.llamea_generation import (
    render_ranking_feedback as _render_ranking_feedback,
)
from mohh.experiments.llamea_persistence import (
    persist_configured_provenance,
    persist_llm_ledger,
    persist_operator,
)
from mohh.experiments.llamea_result_persistence import persist_result
from mohh.experiments.llamea_resume import persist_resume_lineage
from mohh.experiments.llamea_run_status import publish_failed, publish_interrupted
from mohh.experiments.store import ExperimentRun
from mohh.infrastructure.docker_sandbox import DockerSandbox
from mohh.infrastructure.permutation_source_artifact import (
    PermutationSourceArtifact,
)
from mohh.infrastructure.sandbox import (
    BubblewrapSandbox,
    SandboxExecutor,
    SandboxUnavailable,
)
from mohh.infrastructure.sandbox_preflight import probe_sandbox
from mohh.moea.registry import MoeaRegistry
from mohh.problems.registry import ProblemRegistry
from mohh.search.llamea.models import LLaMEAResult

_APPROVED_SANDBOXES = (BubblewrapSandbox, DockerSandbox)

__all__ = [
    "run_llamea_experiment",
    "_provider_factories",
    "_render_prompt",
    "_render_ranking_feedback",
    "_feedback_factory",
]


def run_llamea_experiment(
    config: LLaMEAExperimentConfig,
    *,
    configuration_directory: Path,
    output_root: Path,
    problem_registry: ProblemRegistry | None = None,
    moea_registry: MoeaRegistry | None = None,
    provider_factories: ProviderFactories | None = None,
    sandbox: SandboxExecutor | None = None,
    provenance: Mapping[str, Any] | None = None,
    resume_from: Path | None = None,
) -> LLaMEAResult[PermutationSourceArtifact]:
    """Resolve configured components and run a source-only sandboxed search."""
    setup = prepare_llamea_run(
        config,
        configuration_directory=configuration_directory,
        output_root=output_root,
        problem_registry=problem_registry,
        provenance=provenance,
        resume_from=resume_from,
    )
    run = setup.run
    ledger_path_value: Path | None = None
    experiment_stage = "setup"
    try:
        _persist_resume_lineage(run, setup.source_run)
        persist_configured_provenance(run, config, setup.effective_provenance)
        persist_operator(run, setup.initial_source)
        for source in setup.prior_sources:
            persist_operator(run, source)
        run.publish_status("running", {"dataset_split": config.dataset_split})
        if sandbox is not None and not isinstance(sandbox, _APPROVED_SANDBOXES):
            raise TypeError("generated source requires an approved isolation sandbox")
        active_sandbox = sandbox if sandbox is not None else BubblewrapSandbox()
        experiment_stage = "sandbox-preflight"
        capability = probe_sandbox(active_sandbox, config.sandbox)
        if not capability.available:
            raise SandboxUnavailable(
                capability.diagnostic or "sandbox preflight failed"
            )
        _copy_resume_progress(setup.source_run, run)
        experiment_stage = "evaluation-setup"
        evaluator = build_search_evaluator(
            config,
            setup.problems,
            moea_registry,
            active_sandbox,
            progress_path=run.directory / "evaluation-progress.jsonl",
        )
        search_initial = (
            setup.resume_state.initial_candidate
            if setup.resume_state is not None
            else setup.initial_source
        )
        if setup.prior_sources and setup.resume_state is None:
            experiment_stage = "prior-screening"
            search_initial = screen_prior_sources(
                run, setup.initial_source, setup.prior_sources, evaluator
            )
        experiment_stage = "search"
        ledger_path_value = ledger_path(
            config.generation.ledger_path,
            run.directory,
        )
        _copy_resume_ledger(setup.source_run, run, ledger_path_value)
        result = run_search(
            run,
            config,
            evaluator,
            search_initial,
            provider_factories,
            ledger_path_value,
            setup.prior_sources,
            sandbox=active_sandbox,
            resume_state=setup.resume_state,
        )
        persist_operator(run, result.incumbent, generation=result.iterations)
        persist_result(run, result)
        persist_llm_ledger(run, ledger_path_value)
        run.publish_status(
            "completed",
            {
                "completed_iterations": result.iterations,
                "incumbent_sha256": result.incumbent.artifact_sha256,
            },
        )
        run.verify()
        return result
    except KeyboardInterrupt as error:
        publish_interrupted(run, ledger_path_value, experiment_stage, error)
        raise
    except Exception as error:
        publish_failed(run, ledger_path_value, experiment_stage, error)
        raise


def _persist_resume_lineage(run: ExperimentRun, source: ExperimentRun | None) -> None:
    if source is not None:
        persist_resume_lineage(run, source)


def _copy_resume_progress(
    source: ExperimentRun | None, destination: ExperimentRun
) -> None:
    if source is None:
        return
    if source.directory == destination.directory:
        return
    source_progress = source.directory / "evaluation-progress.jsonl"
    if source_progress.is_file():
        copyfile(source_progress, destination.directory / source_progress.name)


def _copy_resume_ledger(
    source: ExperimentRun | None, destination: ExperimentRun, ledger_path_value: Path
) -> None:
    if source is None:
        return
    if source.directory == destination.directory:
        return
    source_ledger = source.directory / "llm" / ledger_path_value.name
    if source_ledger.is_file():
        ledger_path_value.parent.mkdir(parents=True, exist_ok=True)
        copyfile(source_ledger, ledger_path_value)
