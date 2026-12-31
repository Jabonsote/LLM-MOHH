"""Validate execution history and select complete cells for final-run recovery."""

from __future__ import annotations

from pathlib import Path
from types import MappingProxyType
from typing import Any

from mohh.evaluation.final import FinalObservation
from mohh.experiments.final_observation_reader import (
    observations_from_payload,
    read_final_observations,
)
from mohh.experiments.final_run_config import FinalRunConfig
from mohh.experiments.final_run_execution import FinalCellKey
from mohh.experiments.final_run_resume_contracts import (
    CellAttempts,
    ExpectedCells,
    FinalAttemptHistory,
    observation_key,
    read_object,
)
from mohh.experiments.final_run_resume_execution import read_attempts
from mohh.experiments.final_run_resume_plan import (
    expected_cells,
    missing_budgets,
    observation_budgets,
)
from mohh.experiments.final_run_setup import ResolvedFinalDesign
from mohh.experiments.store import ExperimentRun

__all__ = ["FinalAttemptHistory", "load_final_attempt_history"]


def load_final_attempt_history(
    run: ExperimentRun,
    artifact_records: tuple[dict[str, Any], ...],
    config: FinalRunConfig,
    design: ResolvedFinalDesign,
) -> FinalAttemptHistory:
    """Validate persisted attempts against the run plan and partial observations."""
    observations = _read_persisted_observations(run, artifact_records)
    expected = expected_cells(config, design)
    budget_ids = {item.budget_id: item.evaluations for item in config.budgets}
    observed = observation_budgets(observations, expected, budget_ids, config, design)
    attempts, execution_artifacts = read_attempts(
        run, artifact_records, expected, budget_ids, config, design
    )
    missing = _read_missing_budgets(run, attempts, expected, budget_ids)
    completed_cells = set()
    completed_observations: list[FinalObservation] = []
    next_attempt_numbers = {}
    for cell_key, records in attempts.items():
        latest = records[max(records)]
        for budget_id, captured in latest.items():
            is_observed = budget_id in observed.get(cell_key, {})
            is_missing = (cell_key, budget_id) in missing
            if captured != is_observed or (not captured) != is_missing:
                raise ValueError(
                    "latest execution attempt does not match persisted checkpoint "
                    "evidence"
                )
        if all(latest.values()):
            completed_cells.add(cell_key)
            completed_observations.extend(
                observation
                for observation in observations
                if observation_key(observation) == cell_key
            )
        else:
            next_attempt_numbers[cell_key] = max(records) + 1

    if len(missing) == 0:
        raise ValueError("partial run has no missing final checkpoints")
    return FinalAttemptHistory(
        frozenset(completed_cells),
        tuple(completed_observations),
        MappingProxyType(next_attempt_numbers),
        execution_artifacts,
        len(missing),
        len(observations),
    )


def _read_persisted_observations(
    run: ExperimentRun, artifact_records: tuple[dict[str, Any], ...]
) -> tuple[FinalObservation, ...]:
    path = run.directory / "raw" / "final-observations.json"
    if path.exists():
        return read_final_observations(path)
    rows: list[FinalObservation] = []
    for record in artifact_records:
        if record["category"] != "events":
            continue
        name = Path(record["path"]).name
        if not name.startswith("final-observations-"):
            continue
        payload = read_object(run.directory / record["path"])
        rows.extend(observations_from_payload(payload))
    if not rows:
        raise ValueError("partial run has no persisted final observations")
    return tuple(rows)


def _read_missing_budgets(
    run: ExperimentRun,
    attempts: CellAttempts,
    expected: ExpectedCells,
    budget_ids: dict[str, int],
) -> set[tuple[FinalCellKey, str]]:
    path = run.directory / "events" / "unreached-final-checkpoints.json"
    if path.exists():
        return missing_budgets(run.directory, expected, budget_ids)
    missing: set[tuple[FinalCellKey, str]] = set()
    for key in expected:
        records = attempts.get(key)
        if records is None:
            missing.update((key, budget_id) for budget_id in budget_ids)
            continue
        latest = records[max(records)]
        missing.update(
            (key, budget_id)
            for budget_id, captured in latest.items()
            if not captured
        )
    if not missing:
        raise ValueError("partial run has no missing final checkpoints")
    return missing
