"""Field validation and projection of final-evaluation cells."""

from mohh.evaluation.final_contracts import FRAME_METHODS, FinalObservation
from mohh.evaluation.final_plan_contracts import FinalEvaluationCell


def all_methods() -> set[str]:
    """Return every method participating in a final comparison frame."""
    return set().union(*FRAME_METHODS.values())


def valid_cell(cell: FinalEvaluationCell) -> bool:
    """Check a declared cell's identifiers, method, repetition and provenance."""
    identifiers = (
        cell.candidate_id,
        cell.evaluator_moea_id,
        cell.evaluation_configuration_id,
        cell.instance_id,
        cell.budget_id,
    )
    return (
        all(isinstance(value, str) and value for value in identifiers)
        and isinstance(cell.method, str)
        and cell.method in all_methods()
        and type(cell.repetition_id) is int
        and cell.repetition_id >= 0
        and _valid_optional_identities(cell)
        and _valid_probabilities(cell)
    )


def _valid_optional_identities(cell: FinalEvaluationCell) -> bool:
    values = (
        cell.operator_artifact_id,
        cell.generator_moea_id,
        cell.generator_model_id,
        cell.representative,
        cell.mutation_id,
    )
    return all(
        value is None or (isinstance(value, str) and bool(value.strip()))
        for value in values
    )


def _valid_probabilities(cell: FinalEvaluationCell) -> bool:
    values = (cell.crossover_probability, cell.mutation_probability)
    return all(
        value is None
        or (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and 0 <= value <= 1
        )
        for value in values
    )


def observation_cell(item: FinalObservation) -> FinalEvaluationCell:
    """Project a runtime observation onto its declared matrix coordinates."""
    return FinalEvaluationCell(
        item.candidate_id,
        item.method,
        item.evaluator_moea_id,
        item.evaluation_configuration_id,
        item.instance_id,
        item.repetition,
        item.budget_id,
        item.operator_artifact_id,
        item.generator_moea_id,
        item.generator_model_id,
        item.representative,
        item.mutation_id,
        item.crossover_probability,
        item.mutation_probability,
    )
