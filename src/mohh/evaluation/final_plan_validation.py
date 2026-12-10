"""Validation helpers for declared final-evaluation plans."""

import re
from collections.abc import Mapping

from mohh.evaluation._final_cell_validation import observation_cell, valid_cell
from mohh.evaluation._final_matrix_validation import validate_matrix
from mohh.evaluation.final_plan_contracts import FinalEvaluationCell, PlannedEvaluator

__all__ = ["validate_plan", "validated_instance_hashes", "observation_cell"]


def validate_plan(
    split: str,
    cells: tuple[FinalEvaluationCell, ...],
    evaluators: tuple[PlannedEvaluator, ...],
) -> None:
    """Validate plan inputs and require complete Cartesian coverage."""
    if not isinstance(split, str) or not split or not cells or not evaluators:
        raise ValueError("plan requires split, expected cells, and evaluators")
    if not all(
        isinstance(cell, FinalEvaluationCell) and valid_cell(cell) for cell in cells
    ):
        raise ValueError("plan contains an invalid expected cell")
    if not all(isinstance(item, PlannedEvaluator) for item in evaluators):
        raise ValueError("plan evaluators must be PlannedEvaluator values")
    if len(set(cells)) != len(cells):
        raise ValueError("plan expected cells must be unique")
    pairs = {
        (item.evaluator_moea_id, item.evaluation_configuration_id)
        for item in evaluators
    }
    cell_pairs = {
        (cell.evaluator_moea_id, cell.evaluation_configuration_id) for cell in cells
    }
    if len(pairs) != len(evaluators) or cell_pairs != pairs:
        raise ValueError("plan evaluator settings do not bind its expected cells")
    validate_matrix(cells)


def validated_instance_hashes(
    cells: tuple[FinalEvaluationCell, ...], hashes: Mapping[str, str]
) -> dict[str, str]:
    """Copy and validate the exact instance-to-content hash mapping."""
    values = dict(hashes)
    expected = {cell.instance_id for cell in cells}
    valid = all(
        isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value)
        for value in values.values()
    )
    if set(values) != expected or not valid:
        raise ValueError("plan must bind every instance to a SHA-256 digest")
    return values
