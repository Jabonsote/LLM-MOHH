"""Strict expected-cell contract for final evaluation."""

from dataclasses import asdict, dataclass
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
        return tuple(sorted({cell.budget_id for cell in self.expected_cells}))

    @property
    def plan_id(self) -> str:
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
