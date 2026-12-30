"""Validate persisted observations and missing checkpoints against a final plan."""

from __future__ import annotations

from pathlib import Path

from mohh.evaluation.final import FinalObservation
from mohh.experiments.final_run_config import FinalRunConfig
from mohh.experiments.final_run_execution import FinalCellKey
from mohh.experiments.final_run_resume_contracts import (
    ExpectedCells,
    observation_key,
    read_object,
    record_cell_key,
)
from mohh.experiments.final_run_setup import (
    ResolvedFinalDesign,
    execution_id,
)


def expected_cells(
    config: FinalRunConfig, design: ResolvedFinalDesign
) -> ExpectedCells:
    """Expand the declared matrix into resumable execution cells."""
    expected = {}
    for candidate in config.candidates:
        for evaluator in design.evaluators:
            for instance_id in config.instance_ids:
                if not evaluator.definition.applies_to(instance_id):
                    continue
                for repetition in config.repetitions:
                    key = (
                        candidate.candidate_id,
                        evaluator.configuration_id,
                        instance_id,
                        repetition.repetition,
                        repetition.seed,
                    )
                    expected[key] = (
                        candidate,
                        evaluator,
                        instance_id,
                        repetition.seed,
                    )
    return expected


def observation_budgets(
    observations: tuple[FinalObservation, ...],
    expected_cells: ExpectedCells,
    budget_ids: dict[str, int],
    config: FinalRunConfig,
    design: ResolvedFinalDesign,
) -> dict[FinalCellKey, dict[str, FinalObservation]]:
    """Index observations by cell and budget after exact identity checks."""
    observed: dict[FinalCellKey, dict[str, FinalObservation]] = {}
    for observation in observations:
        key = observation_key(observation)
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


def missing_budgets(
    directory: Path,
    expected_cells: ExpectedCells,
    budget_ids: dict[str, int],
) -> set[tuple[FinalCellKey, str]]:
    """Read the explicit list of checkpoints absent from a partial run."""
    payload = read_object(directory / "events" / "unreached-final-checkpoints.json")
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
        key = record_cell_key(record)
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
