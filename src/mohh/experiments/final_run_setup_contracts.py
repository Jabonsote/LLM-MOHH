"""Resolved design contracts exposed by the final-run setup API."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from mohh.evaluation.final import FinalEvaluationPlan
from mohh.evaluation.final_plan_contracts import PlannedEvaluator
from mohh.experiments.final_run_config import FinalRunEvaluator
from mohh.moea.pymoo_contracts import PymooRunConfig
from mohh.problems.contracts import Problem


@dataclass(frozen=True)
class ResolvedFinalEvaluator:
    definition: FinalRunEvaluator
    algorithm: PymooRunConfig
    configuration_id: str
    planned: PlannedEvaluator


@dataclass(frozen=True)
class ResolvedFinalDesign:
    manifest: dict[str, Any]
    instances: dict[str, tuple[Problem, str]]
    evaluators: tuple[ResolvedFinalEvaluator, ...]
    plan: FinalEvaluationPlan
    configuration: dict[str, Any]
