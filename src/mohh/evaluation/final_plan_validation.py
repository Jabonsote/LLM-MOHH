"""Validation helpers for declared final-evaluation plans."""

import re
from collections.abc import Callable, Mapping
from typing import TypeVar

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
    cell_pairs = {
        (cell.evaluator_moea_id, cell.evaluation_configuration_id) for cell in cells
    }
    if len(pairs) != len(evaluators) or cell_pairs != pairs:
        raise ValueError("plan evaluator settings do not bind its expected cells")
    _validate_matrix(cells)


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


def _validate_matrix(
    cells: tuple[FinalEvaluationCell, ...],
) -> None:
    candidate_pairs = {(cell.candidate_id, cell.method) for cell in cells}
    if len({candidate for candidate, _ in candidate_pairs}) != len(candidate_pairs):
        raise ValueError("candidate IDs must identify one method each")
    if {cell.method for cell in cells} != _all_methods():
        raise ValueError("plan must include every final-frame method")

    candidate_identity = _unique_projection(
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
    evaluator_identity = _unique_projection(
        cells,
        lambda item: (item.evaluator_moea_id, item.evaluation_configuration_id),
        lambda item: (
            item.mutation_id,
            item.crossover_probability,
            item.mutation_probability,
        ),
        "evaluator variation must be consistent across the declared matrix",
    )
    instances = {cell.instance_id for cell in cells}
    repetitions = {cell.repetition_id for cell in cells}
    budgets = {cell.budget_id for cell in cells}
    expected_count = (
        len(candidate_identity)
        * len(evaluator_identity)
        * len(instances)
        * len(repetitions)
        * len(budgets)
    )
    if len(cells) != expected_count:
        raise ValueError("plan cells must cover the complete declared matrix")


CellIdentity = TypeVar("CellIdentity")
Projection = TypeVar("Projection")


def _unique_projection(
    cells: tuple[FinalEvaluationCell, ...],
    key: Callable[[FinalEvaluationCell], CellIdentity],
    project: Callable[[FinalEvaluationCell], Projection],
    error_message: str,
) -> dict[CellIdentity, Projection]:
    values: dict[CellIdentity, Projection] = {}
    for cell in cells:
        identity = key(cell)
        projected = project(cell)
        if identity in values and values[identity] != projected:
            raise ValueError(error_message)
        values[identity] = projected
    return values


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
        item.operator_artifact_id,
        item.generator_moea_id,
        item.generator_model_id,
        item.representative,
        item.mutation_id,
        item.crossover_probability,
        item.mutation_probability,
    )
