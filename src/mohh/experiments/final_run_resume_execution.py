"""Read and validate persisted MOEA attempts from a partial final run."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from mohh.experiments.final_run_config import FinalRunConfig
from mohh.experiments.final_run_execution import FinalCellKey
from mohh.experiments.final_run_resume_contracts import (
    CellAttempts,
    ExecutionArtifacts,
    ExpectedCells,
    read_object,
    record_cell_key,
)
from mohh.experiments.final_run_setup import ResolvedFinalDesign, execution_id
from mohh.experiments.store import ExperimentRun


def read_attempts(
    run: ExperimentRun,
    artifact_records: tuple[dict[str, Any], ...],
    expected_cells: ExpectedCells,
    budget_ids: dict[str, int],
    config: FinalRunConfig,
    design: ResolvedFinalDesign,
) -> tuple[CellAttempts, ExecutionArtifacts]:
    """Collect execution evidence and require a contiguous attempt sequence."""
    attempts: CellAttempts = {}
    artifacts = []
    for record in artifact_records:
        relative = record["path"]
        if record["category"] != "events":
            continue
        name = Path(relative).name
        if name.startswith("final-observations-"):
            artifacts.append((name, (run.directory / relative).read_bytes()))
            continue
        if not name.startswith("final-execution-"):
            continue
        path = run.directory / relative
        payload = read_object(path)
        key, attempt_number, checkpoints = parse_attempt(
            payload, expected_cells, budget_ids, config, design
        )
        if path.name not in {
            f"final-execution-{execution_id(*key)}.json",
            (f"final-execution-{execution_id(*key)}-attempt-{attempt_number:04}.json"),
        }:
            raise ValueError("partial run execution filename does not match identity")
        cell_attempts = attempts.setdefault(key, {})
        if attempt_number in cell_attempts:
            raise ValueError("partial run contains a duplicate execution attempt")
        cell_attempts[attempt_number] = checkpoints
        artifacts.append((path.name, path.read_bytes()))
    for cell_attempts in attempts.values():
        if sorted(cell_attempts) != list(range(1, max(cell_attempts) + 1)):
            raise ValueError("partial run execution attempt sequence has a gap")
    return attempts, tuple(artifacts)


def parse_attempt(
    payload: dict[str, Any],
    expected_cells: ExpectedCells,
    budget_ids: dict[str, int],
    config: FinalRunConfig,
    design: ResolvedFinalDesign,
) -> tuple[FinalCellKey, int, dict[str, bool]]:
    """Validate one MOEA execution record against its declared cell."""
    if set(payload) != {"schema", "run_id", "identity", "timing", "checkpoints"} or (
        payload.get("schema") != "moea-execution-evidence-1"
    ):
        raise ValueError("partial run execution evidence schema is invalid")
    identity = payload.get("identity")
    if not isinstance(identity, dict):
        raise ValueError("partial run execution identity is invalid")
    key = record_cell_key(identity)
    expected = expected_cells.get(key)
    if expected is None:
        raise ValueError("partial run contains an execution outside its plan")
    candidate, evaluator, instance_id, seed = expected
    attempt_number = identity.get("attempt_number", 1)
    timing = payload.get("timing")
    elapsed_ns = timing.get("elapsed_ns") if isinstance(timing, dict) else None
    if (
        type(attempt_number) is not int
        or attempt_number < 1
        or payload.get("run_id") != execution_id(*key)
        or type(elapsed_ns) is not int
        or elapsed_ns < 0
        or identity.get("method") != candidate.method
        or identity.get("operator_artifact_id") != candidate.operator_artifact_id
        or identity.get("evaluator_moea_id") != evaluator.definition.evaluator_moea_id
        or identity.get("instance_sha256") != design.plan.instance_sha256[instance_id]
        or identity.get("dataset_split") != config.dataset_split
        or identity.get("sampling_configuration_id") != config.sampling_configuration_id
        or identity.get("seed") != seed
    ):
        raise ValueError("partial run execution identity does not match its plan")
    checkpoints = payload.get("checkpoints")
    if not isinstance(checkpoints, list) or len(checkpoints) != len(budget_ids):
        raise ValueError("partial run execution checkpoints are invalid")
    expected_budgets = sorted(budget_ids.values())
    statuses: dict[str, bool] = {}
    for checkpoint, evaluations in zip(checkpoints, expected_budgets, strict=True):
        if (
            not isinstance(checkpoint, dict)
            or set(checkpoint)
            != {
                "requested_evaluations",
                "status",
                "actual_evaluations",
                "generation",
                "completed_generations",
                "population_size",
                "front",
                "solutions",
            }
            or checkpoint.get("requested_evaluations") != evaluations
            or checkpoint.get("status") not in {"captured", "not_captured"}
        ):
            raise ValueError("partial run execution checkpoint is invalid")
        budget_id = next(
            key for key, value in budget_ids.items() if value == evaluations
        )
        statuses[budget_id] = checkpoint["status"] == "captured"
    return key, attempt_number, statuses
