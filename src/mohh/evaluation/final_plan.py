"""Strict expected-cell contract for final evaluation."""

from dataclasses import asdict, dataclass
from functools import cached_property
from types import MappingProxyType
from typing import Mapping

from mohh.core.identity import config_id
from mohh.evaluation.final_contracts import FRAME_METHODS, FinalObservation
from mohh.evaluation.final_plan_contracts import FinalEvaluationCell, PlannedEvaluator
from mohh.evaluation.final_plan_validation import (
    observation_cell,
    validate_plan,
    validated_instance_hashes,
)


@dataclass(frozen=True)
class FinalEvaluationPlan:
    """Declared exact cells and provenance for strict frame scoring."""

    expected_cells: tuple[FinalEvaluationCell, ...]
    evaluators: tuple[PlannedEvaluator, ...]
    dataset_split: str
    instance_sha256: Mapping[str, str]

    def __post_init__(self) -> None:
        object.__setattr__(self, "expected_cells", tuple(self.expected_cells))
        object.__setattr__(self, "evaluators", tuple(self.evaluators))
        validate_plan(self.dataset_split, self.expected_cells, self.evaluators)
        hashes = validated_instance_hashes(self.expected_cells, self.instance_sha256)
        object.__setattr__(self, "instance_sha256", MappingProxyType(hashes))

    @property
    def budget_ids(self) -> tuple[str, ...]:
        """Return the distinct budget identifiers covered by the plan, sorted.

        The ordering is deterministic so the result can be used directly as a
        canonical iteration order over budgets.
        """
        return tuple(sorted({cell.budget_id for cell in self.expected_cells}))

    @cached_property
    def plan_id(self) -> str:
        """Return the deterministic content identifier of this plan.

        Cells are sorted by their canonical hash and evaluators by identity
        pair, so the identifier does not depend on declaration order. Raises
        ``ValueError`` if any planned evaluator's settings no longer match its
        configuration ID. The value is computed once per plan instance: the
        plan is immutable, so repeated accesses reuse the same identifier.
        """
        for evaluator in self.evaluators:
            evaluator.validate()
        return "final-plan-v1:" + config_id(
            {
                "dataset_split": self.dataset_split,
                "instance_sha256": dict(self.instance_sha256),
                "cells": sorted(
                    (asdict(cell) for cell in self.expected_cells), key=config_id
                ),
                "evaluators": sorted(
                    (item.evaluator_moea_id, item.evaluation_configuration_id)
                    for item in self.evaluators
                ),
            }
        )

    def validate_cells(
        self, frame_id: str, budget_id: str, observations: tuple[FinalObservation, ...]
    ) -> None:
        """Require observations to match the plan exactly for one frame and budget.

        The observed cells must equal the declared cells whose method belongs to
        ``frame_id`` and whose budget is ``budget_id``, with no missing or extra
        entries, and every observation must carry the plan's dataset split and
        instance content hash. Raises ``ValueError`` on an unknown frame, an
        inconsistent evaluator configuration, a cell mismatch, or a differing
        split or instance digest.
        """
        if frame_id not in FRAME_METHODS:
            raise ValueError(f"unknown final comparison frame: {frame_id}")
        for evaluator in self.evaluators:
            evaluator.validate()
        expected = {
            cell
            for cell in self.expected_cells
            if cell.method in FRAME_METHODS[frame_id] and cell.budget_id == budget_id
        }
        actual = {observation_cell(item) for item in observations}
        if not expected or actual != expected:
            raise ValueError(
                f"frame {frame_id!r}, budget {budget_id!r} does not match plan cells"
            )
        for item in observations:
            if item.dataset_split != self.dataset_split:
                raise ValueError("observation dataset split differs from plan")
            if self.instance_sha256.get(item.instance_id) != item.instance_sha256:
                raise ValueError("observation instance content differs from plan")


__all__ = ["FinalEvaluationCell", "FinalEvaluationPlan", "PlannedEvaluator"]
