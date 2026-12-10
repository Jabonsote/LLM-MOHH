"""Stable cell identity, attempt numbering and missing-checkpoint evidence."""

from collections.abc import Mapping

from mohh.experiments.final_checkpoints import FinalCheckpointStatus
from mohh.experiments.final_run_config import FinalRunCandidate, FinalRunRepetition
from mohh.experiments.final_run_setup import ResolvedFinalEvaluator

FinalCellKey = tuple[str, str, str, int, int]


def final_cell_key(
    candidate: FinalRunCandidate,
    evaluator: ResolvedFinalEvaluator,
    instance_id: str,
    repetition: FinalRunRepetition,
) -> FinalCellKey:
    """Return the stable identity for one full solver execution cell."""
    return (
        candidate.candidate_id,
        evaluator.configuration_id,
        instance_id,
        repetition.repetition,
        repetition.seed,
    )


def resolve_attempt_number(
    cell_key: FinalCellKey,
    next_attempt_numbers: Mapping[FinalCellKey, int] | None,
) -> int:
    """Return the assigned attempt, defaulting to the first execution."""
    if next_attempt_numbers is None:
        return 1
    try:
        return next_attempt_numbers[cell_key]
    except KeyError as error:
        raise ValueError(
            "incomplete final cell is missing its next attempt number"
        ) from error


def missing_checkpoint_record(
    candidate: FinalRunCandidate,
    evaluator: ResolvedFinalEvaluator,
    instance_id: str,
    repetition: FinalRunRepetition,
    budget_id: str,
    requested_evaluations: int,
) -> dict[str, object]:
    """Describe a requested budget that a completed MOEA did not capture."""
    return {
        "candidate_id": candidate.candidate_id,
        "operator_artifact_id": candidate.operator_artifact_id,
        "evaluator_moea_id": evaluator.definition.evaluator_moea_id,
        "evaluation_configuration_id": evaluator.configuration_id,
        "instance_id": instance_id,
        "repetition": repetition.repetition,
        "seed": repetition.seed,
        "budget_id": budget_id,
        "requested_evaluations": requested_evaluations,
        "status": FinalCheckpointStatus.NOT_CAPTURED.value,
    }
