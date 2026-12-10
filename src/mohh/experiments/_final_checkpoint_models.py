"""Budget checkpoint states for final evaluations."""

from dataclasses import dataclass
from enum import StrEnum

from mohh.evaluation.final import FinalObservation


class FinalCheckpointStatus(StrEnum):
    """Availability of one requested budget in a final-evaluation run."""

    CAPTURED = "captured"
    NOT_CAPTURED = "not_captured"


@dataclass(frozen=True)
class FinalCheckpointState:
    """Preserve a budget label and its actual capture status."""

    budget_id: str
    requested_evaluations: int
    status: FinalCheckpointStatus
    actual_evaluations: int | None
    completed_generations: int | None


@dataclass(frozen=True)
class FinalCheckpointBatch:
    """Partial observations and explicit status for every requested budget."""

    observations: tuple[FinalObservation, ...]
    states: tuple[FinalCheckpointState, ...]

    @property
    def complete(self) -> bool:
        """Whether every requested checkpoint was captured."""
        return all(
            state.status is FinalCheckpointStatus.CAPTURED for state in self.states
        )

    @property
    def missing(self) -> tuple[FinalCheckpointState, ...]:
        """Requested budgets that did not produce a usable checkpoint."""
        return tuple(
            state
            for state in self.states
            if state.status is FinalCheckpointStatus.NOT_CAPTURED
        )
