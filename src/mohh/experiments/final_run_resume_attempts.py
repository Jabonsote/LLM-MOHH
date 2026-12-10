"""Validate execution history and select complete cells for final-run recovery."""

from __future__ import annotations

from types import MappingProxyType
from typing import Any

from mohh.evaluation.final import FinalObservation
from mohh.experiments.final_observation_reader import read_final_observations
from mohh.experiments.final_run_config import FinalRunConfig
from mohh.experiments.final_run_resume_contracts import (
    FinalAttemptHistory,
    observation_key,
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
    observations = read_final_observations(
        run.directory / "raw" / "final-observations.json"
    )
    expected = expected_cells(config, design)
    budget_ids = {item.budget_id: item.evaluations for item in config.budgets}
    observed = observation_budgets(observations, expected, budget_ids, config, design)
    missing = missing_budgets(run.directory, expected, budget_ids)
    attempts, execution_artifacts = read_attempts(
        run, artifact_records, expected, budget_ids, config, design
    )
    if set(attempts) != set(expected):
        raise ValueError("partial run does not contain every declared execution cell")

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
