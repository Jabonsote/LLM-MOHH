"""Validation helpers for declared final-evaluation plans."""

import re
from collections.abc import Mapping

from mohh.evaluation.final_contracts import FRAME_METHODS, FinalObservation
from mohh.evaluation.final_plan_contracts import FinalEvaluationCell, PlannedEvaluator


def validate_plan(
    split: str,
    cells: tuple[FinalEvaluationCell, ...],
    evaluators: tuple[PlannedEvaluator, ...],
) -> None:
    """Validate plan inputs and require complete Cartesian coverage."""
    if not isinstance(split, str) or not split or not cells or not evaluators:
        raise ValueError("plan requires split, expected cells, and evaluators")
    if not all(
        isinstance(cell, FinalEvaluationCell) and _valid_cell(cell) for cell in cells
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
    if len(pairs) != len(evaluators) or any(
        not _bound_cell(cell, pairs) for cell in cells
    ):
        raise ValueError("plan evaluator settings do not bind its expected cells")
    _validate_matrix(cells, pairs)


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


def _valid_cell(cell: FinalEvaluationCell) -> bool:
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
        and cell.method in _all_methods()
        and type(cell.repetition_id) is int
        and cell.repetition_id >= 0
    )


def _validate_matrix(
    cells: tuple[FinalEvaluationCell, ...], pairs: set[tuple[str, str]]
) -> None:
    candidate_pairs = {(cell.candidate_id, cell.method) for cell in cells}
    if len({candidate for candidate, _ in candidate_pairs}) != len(candidate_pairs):
        raise ValueError("candidate IDs must identify one method each")
    if {cell.method for cell in cells} != _all_methods():
        raise ValueError("plan must include every final-frame method")
    expected_count = _cell_count(cells, pairs, candidate_pairs)
    if len(cells) != expected_count:
        raise ValueError("plan cells must cover the complete declared matrix")


def _cell_count(
    cells: tuple[FinalEvaluationCell, ...],
    evaluator_pairs: set[tuple[str, str]],
    candidate_pairs: set[tuple[str, str]],
) -> int:
    dimensions = (
        len(candidate_pairs),
        len(evaluator_pairs),
        len({cell.instance_id for cell in cells}),
        len({cell.repetition_id for cell in cells}),
        len({cell.budget_id for cell in cells}),
    )
    total = 1
    for size in dimensions:
        total *= size
    return total


def _bound_cell(
    cell: FinalEvaluationCell, evaluator_pairs: set[tuple[str, str]]
) -> bool:
    return (cell.evaluator_moea_id, cell.evaluation_configuration_id) in evaluator_pairs


def _all_methods() -> set[str]:
    return set().union(*FRAME_METHODS.values())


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
    )
