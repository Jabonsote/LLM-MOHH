"""Shared types and readers for partial final-run recovery."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mohh.evaluation.final import FinalObservation
from mohh.experiments.final_run_config import FinalRunCandidate
from mohh.experiments.final_run_execution import FinalCellKey
from mohh.experiments.final_run_setup import ResolvedFinalEvaluator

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


def record_cell_key(record: dict[str, Any]) -> FinalCellKey:
    """Read and validate one cell identity from a persisted JSON record."""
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


def observation_key(observation: FinalObservation) -> FinalCellKey:
    """Project an observation onto its execution cell identity."""
    return (
        observation.candidate_id,
        observation.evaluation_configuration_id,
        observation.instance_id,
        observation.repetition,
        observation.seed,
    )


def read_object(path: Path) -> dict[str, Any]:
    """Read one JSON object or raise a bounded diagnostic."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read partial-run artifact {path.name}") from error
    if not isinstance(payload, dict):
        raise ValueError(f"partial-run artifact {path.name} must be a JSON object")
    return payload
