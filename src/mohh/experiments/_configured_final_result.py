"""Published final-evaluation run and its in-memory evidence."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from mohh.evaluation.final import FinalObservation
from mohh.experiments.store import ExperimentRun


@dataclass(frozen=True)
class FinalExecutionResult:
    """Published run and its in-memory evidence for downstream use."""

    run: ExperimentRun
    observations: tuple[FinalObservation, ...]
    frame_artifacts: tuple[dict[str, Any], ...]
    status: str
    missing_checkpoints: tuple[dict[str, object], ...]
