"""Complete-matrix coverage validation for final-evaluation plans."""

from collections.abc import Callable
from typing import TypeVar

from mohh.evaluation._final_cell_validation import all_methods
from mohh.evaluation.final_contracts import FRAME_METHODS, REQUIRED_FINAL_METHODS
from mohh.evaluation.final_plan_contracts import FinalEvaluationCell

CellIdentity = TypeVar("CellIdentity")
Projection = TypeVar("Projection")


def validate_matrix(cells: tuple[FinalEvaluationCell, ...]) -> None:
    """Require consistent identities and complete Cartesian cell coverage."""
    candidate_pairs = {(cell.candidate_id, cell.method) for cell in cells}
    if len({candidate for candidate, _ in candidate_pairs}) != len(candidate_pairs):
        raise ValueError("candidate IDs must identify one method each")
    methods = {cell.method for cell in cells}
    # At least one frame must be buildable from the declared methods (e.g. a
    # GE-only plan builds ``ge_vs_classics``); frames whose required families
    # are absent are skipped at publication instead of failing the plan.
    buildable = any(
        (frame_methods & REQUIRED_FINAL_METHODS) <= methods
        for frame_methods in FRAME_METHODS.values()
    )
    if not buildable:
        raise ValueError("plan must include every required method of a final frame")
    if not methods <= all_methods():
        raise ValueError("plan declares an unknown final-frame method")

    candidate_identity = unique_projection(
        cells,
        lambda item: item.candidate_id,
        lambda item: (
            item.method,
            item.operator_artifact_id,
            item.generator_moea_id,
            item.generator_model_id,
            item.representative,
        ),
        "candidate metadata must be consistent across the declared matrix",
    )
    evaluator_identity = unique_projection(
        cells,
        lambda item: (item.evaluator_moea_id, item.evaluation_configuration_id),
        lambda item: (
            item.mutation_id,
            item.crossover_probability,
            item.mutation_probability,
        ),
        "evaluator variation must be consistent across the declared matrix",
    )
    repetitions = {cell.repetition_id for cell in cells}
    budgets = {cell.budget_id for cell in cells}
    expected_count = (
        len(candidate_identity)
        * len(repetitions)
        * len(budgets)
        * sum(
            len(
                {
                    cell.instance_id
                    for cell in cells
                    if (cell.evaluator_moea_id, cell.evaluation_configuration_id)
                    == evaluator
                }
            )
            for evaluator in evaluator_identity
        )
    )
    if len(cells) != expected_count:
        raise ValueError("plan cells must cover the complete declared matrix")


def unique_projection(
    cells: tuple[FinalEvaluationCell, ...],
    key: Callable[[FinalEvaluationCell], CellIdentity],
    project: Callable[[FinalEvaluationCell], Projection],
    error_message: str,
) -> dict[CellIdentity, Projection]:
    """Collect a projection requiring one consistent value per identity."""
    values: dict[CellIdentity, Projection] = {}
    for cell in cells:
        identity = key(cell)
        projected = project(cell)
        if identity in values and values[identity] != projected:
            raise ValueError(error_message)
        values[identity] = projected
    return values
