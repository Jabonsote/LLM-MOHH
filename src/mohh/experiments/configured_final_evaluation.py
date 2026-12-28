"""Run a declared final-evaluation design and publish scientific evidence."""

from __future__ import annotations

from pathlib import Path

from mohh.experiments._configured_final_publication import (
    publish_execution_result,
    running_details,
)
from mohh.experiments._configured_final_result import FinalExecutionResult
from mohh.experiments._configured_final_resume import (
    copy_resume_evidence,
    validate_resume_output_root,
)
from mohh.experiments._configured_final_setup import (
    OperatorResolver,
    create_run,
    operator_spec,
    resolve_execution,
    write_inputs,
)
from mohh.experiments.final_run_config import FinalRunCandidate, FinalRunConfig
from mohh.experiments.final_run_execution import evaluate_final_cells
from mohh.experiments.final_run_resume import FinalRunResumeState
from mohh.experiments.final_run_setup import ResolvedFinalDesign
from mohh.experiments.store import ExperimentRun
from mohh.moea.composition import default_moea_registry
from mohh.moea.registry import MoeaRegistry
from mohh.operators.permutation import PairOperator


def run_configured_final_evaluation(
    config: FinalRunConfig,
    output_root: Path,
    *,
    operator_resolver: OperatorResolver,
    registry: MoeaRegistry | None = None,
    resume_state: FinalRunResumeState | None = None,
) -> FinalExecutionResult:
    """Execute declared cells using trusted operator and MOEA registries."""
    if not isinstance(config, FinalRunConfig):
        raise TypeError("config must be a validated FinalRunConfig")
    if not callable(operator_resolver):
        raise TypeError("operator_resolver must be callable")
    if resume_state is not None and config != resume_state.config:
        raise ValueError("resume configuration does not match the source run")
    if resume_state is not None:
        validate_resume_output_root(resume_state, output_root)
    moea_registry = registry or default_moea_registry()
    design, candidates = resolve_execution(
        config, operator_resolver, moea_registry, resume_state
    )
    specs = (
        tuple(
            operator_spec(operator_resolver, candidate)
            for candidate in config.candidates
        )
        if registry is None
        else ()
    )
    run = create_run(config, design, output_root)
    try:
        return _execute_final_cells(
            run, config, design, candidates, moea_registry, resume_state, specs
        )
    except BaseException as error:
        try:
            run.publish_status(
                "interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                {"error_type": type(error).__name__, "message": str(error)},
            )
        except OSError as status_error:
            error.add_note(f"Could not persist failure status: {status_error}")
        raise


def _execute_final_cells(
    run: ExperimentRun,
    config: FinalRunConfig,
    design: ResolvedFinalDesign,
    candidates: tuple[tuple[FinalRunCandidate, PairOperator], ...],
    registry: MoeaRegistry,
    resume_state: FinalRunResumeState | None,
    operator_specs: tuple[object, ...],
) -> FinalExecutionResult:
    run.publish_status("running", running_details(design, resume_state))
    write_inputs(run, design.manifest, design.configuration)
    if resume_state is not None:
        copy_resume_evidence(run, resume_state)
    history = resume_state.history if resume_state is not None else None
    batch = evaluate_final_cells(
        config,
        design,
        candidates,
        registry,
        run,
        completed_cell_keys=(
            history.completed_cell_keys if history is not None else frozenset()
        ),
        completed_observations=(
            history.completed_observations if history is not None else ()
        ),
        next_attempt_numbers=(
            history.next_attempt_numbers if history is not None else None
        ),
        operator_specs=operator_specs,
    )
    return publish_execution_result(
        run, batch.observations, batch.missing_checkpoints, design
    )
