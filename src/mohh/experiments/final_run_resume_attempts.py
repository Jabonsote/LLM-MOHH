"""Validate execution history and select complete cells for final-run recovery."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

from mohh.evaluation.final import FinalObservation
from mohh.experiments.final_observation_reader import read_final_observations
from mohh.experiments.final_run_config import FinalRunCandidate, FinalRunConfig
from mohh.experiments.final_run_execution import FinalCellKey
from mohh.experiments.final_run_setup import (
    ResolvedFinalDesign,
    ResolvedFinalEvaluator,
    execution_id,
)
from mohh.experiments.store import ExperimentRun

AttemptStatuses = dict[str, bool]
CellAttempts = dict[FinalCellKey, dict[int, AttemptStatuses]]
ExecutionArtifacts = tuple[tuple[str, bytes], ...]
ExpectedCells = dict[
    FinalCellKey, tuple[FinalRunCandidate, ResolvedFinalEvaluator, str, int]
]


@dataclass(frozen=True)
class FinalAttemptHistory:
    """Verified complete-cell evidence and attempt counters from one partial run."""

    completed_cell_keys: frozenset[FinalCellKey]
    completed_observations: tuple[FinalObservation, ...]
    next_attempt_numbers: Mapping[FinalCellKey, int]
    execution_artifacts: tuple[tuple[str, bytes], ...]
    missing_checkpoint_count: int
    observation_count: int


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
    expected_cells = _expected_cells(config, design)
    budget_ids = {item.budget_id: item.evaluations for item in config.budgets}
    observed = _observation_budgets(
        observations, expected_cells, budget_ids, config, design
    )
    missing = _missing_budgets(run.directory, expected_cells, budget_ids)
    attempts, execution_artifacts = _read_attempts(
        run, artifact_records, expected_cells, budget_ids, config, design
    )
    if set(attempts) != set(expected_cells):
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
                if _observation_key(observation) == cell_key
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


def _expected_cells(
    config: FinalRunConfig, design: ResolvedFinalDesign
) -> ExpectedCells:
    expected = {}
    for candidate in config.candidates:
        for evaluator in design.evaluators:
            for instance_id in config.instance_ids:
                for repetition in config.repetitions:
                    key = (
                        candidate.candidate_id,
                        evaluator.configuration_id,
                        instance_id,
                        repetition.repetition,
                        repetition.seed,
                    )
                    expected[key] = (candidate, evaluator, instance_id, repetition.seed)
    return expected


def _observation_budgets(
    observations: tuple[FinalObservation, ...],
    expected_cells: ExpectedCells,
    budget_ids: dict[str, int],
    config: FinalRunConfig,
    design: ResolvedFinalDesign,
) -> dict[FinalCellKey, dict[str, FinalObservation]]:
    observed: dict[FinalCellKey, dict[str, FinalObservation]] = {}
    for observation in observations:
        key = _observation_key(observation)
        expected = expected_cells.get(key)
        if expected is None:
            raise ValueError("partial run contains an observation outside its plan")
        candidate, evaluator, instance_id, seed = expected
        if (
            observation.method != candidate.method
            or observation.operator_artifact_id != candidate.operator_artifact_id
            or observation.evaluator_moea_id != evaluator.definition.evaluator_moea_id
            or observation.instance_id != instance_id
            or observation.instance_sha256 != design.plan.instance_sha256[instance_id]
            or observation.dataset_split != config.dataset_split
            or observation.seed != seed
            or observation.run_id != execution_id(*key)
        ):
            raise ValueError("partial run observation identity does not match its plan")
        evaluations = budget_ids.get(observation.budget_id)
        if (
            evaluations is None
            or observation.requested_evaluations != evaluations
            or observation.budget_id in observed.setdefault(key, {})
        ):
            raise ValueError(
                "partial run contains duplicate or invalid budget evidence"
            )
        observed[key][observation.budget_id] = observation
    return observed


def _missing_budgets(
    directory: Path,
    expected_cells: ExpectedCells,
    budget_ids: dict[str, int],
) -> set[tuple[FinalCellKey, str]]:
    payload = _read_object(directory / "events" / "unreached-final-checkpoints.json")
    if set(payload) != {"schema", "missing"} or payload["schema"] != (
        "final-checkpoint-status-1"
    ):
        raise ValueError("partial run checkpoint status artifact is invalid")
    records = payload["missing"]
    if not isinstance(records, list) or not records:
        raise ValueError("partial run must list missing checkpoints")
    missing = set()
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("partial run missing-checkpoint record is invalid")
        key = _record_cell_key(record)
        budget_id = record.get("budget_id")
        expected = expected_cells.get(key)
        if expected is None:
            raise ValueError("partial run missing-checkpoint identity is invalid")
        candidate, evaluator, _, _ = expected
        if (
            not isinstance(budget_id, str)
            or budget_id not in budget_ids
            or record.get("requested_evaluations") != budget_ids[budget_id]
            or record.get("status") != "not_captured"
            or record.get("operator_artifact_id") != candidate.operator_artifact_id
            or record.get("evaluator_moea_id") != evaluator.definition.evaluator_moea_id
            or (key, budget_id) in missing
        ):
            raise ValueError("partial run missing-checkpoint identity is invalid")
        missing.add((key, budget_id))
    return missing


def _read_attempts(
    run: ExperimentRun,
    artifact_records: tuple[dict[str, Any], ...],
    expected_cells: ExpectedCells,
    budget_ids: dict[str, int],
    config: FinalRunConfig,
    design: ResolvedFinalDesign,
) -> tuple[CellAttempts, ExecutionArtifacts]:
    attempts: CellAttempts = {}
    artifacts = []
    for record in artifact_records:
        relative = record["path"]
        if record["category"] != "events" or not Path(relative).name.startswith(
            "final-execution-"
        ):
            continue
        path = run.directory / relative
        payload = _read_object(path)
        key, attempt_number, checkpoints = _parse_attempt(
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


def _parse_attempt(
    payload: dict[str, Any],
    expected_cells: ExpectedCells,
    budget_ids: dict[str, int],
    config: FinalRunConfig,
    design: ResolvedFinalDesign,
) -> tuple[FinalCellKey, int, dict[str, bool]]:
    if set(payload) != {"schema", "run_id", "identity", "timing", "checkpoints"} or (
        payload.get("schema") != "moea-execution-evidence-1"
    ):
        raise ValueError("partial run execution evidence schema is invalid")
    identity = payload.get("identity")
    if not isinstance(identity, dict):
        raise ValueError("partial run execution identity is invalid")
    key = _record_cell_key(identity)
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


def _record_cell_key(record: dict[str, Any]) -> FinalCellKey:
    candidate_id = record.get("candidate_id")
    configuration_id = record.get("evaluation_configuration_id")
    instance_id = record.get("instance_id")
    repetition = record.get("repetition")
    seed = record.get("seed")
    if not isinstance(candidate_id, str) or not candidate_id:
        raise ValueError("partial run cell identity is invalid")
    if not isinstance(configuration_id, str) or not configuration_id:
        raise ValueError("partial run cell identity is invalid")
    if not isinstance(instance_id, str) or not instance_id:
        raise ValueError("partial run cell identity is invalid")
    if type(repetition) is not int or type(seed) is not int:
        raise ValueError("partial run cell identity is invalid")
    return candidate_id, configuration_id, instance_id, repetition, seed


def _observation_key(observation: FinalObservation) -> FinalCellKey:
    return (
        observation.candidate_id,
        observation.evaluation_configuration_id,
        observation.instance_id,
        observation.repetition,
        observation.seed,
    )


def _read_object(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read partial-run artifact {path.name}") from error
    if not isinstance(payload, dict):
        raise ValueError(f"partial-run artifact {path.name} must be a JSON object")
    return payload
